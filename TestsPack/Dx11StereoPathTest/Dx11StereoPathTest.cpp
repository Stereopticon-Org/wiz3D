/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of the DX10/DX11 wrapper's clip-space stereo (S3DWrapper10, StereoState.h): the formulas each site
// applies, restated here, against the model of Shared/StereoControls.h (x_clip += e * (w - c), camera offset
// t = e * c / p00), with real projection matrices. The inverse patch is Shared/StereoMatrix.h's own, fed as the wrapper
// feeds it. Also the depth-assist wiring (SceneDepth11.h, DepthAssist.h, SwapChain11Proxy::PlaceSight): the depth map
// from the scene z row, the GPU reduction's arithmetic, the correlator's conversion, the laser sight's offsets and the
// shader bounds of the overlay clamp and of the scene sprites'. Build and run: TestsPack\Dx11StereoPathTest\run.bat

#include <stdio.h>
#include <math.h>
#include <string.h>
#include <float.h>

#include "../../Shared/StereoControls.h"
#include "../../Shared/StereoMatrix.h"
#include "../../Shared/DepthSource.h"
#include "../../Shared/CrosshairPlacement.h"
#include "../../Shared/AutoConvergence.h"

using namespace wiz3d;

static int g_failures = 0;
static int g_checks   = 0;

static void Check(const char* what, double got, double want, double tol)
{
    ++g_checks;
    const double err = fabs(got - want);
    if (!(err <= tol * (1.0 + fabs(want))))
    {
        ++g_failures;
        printf("  FAIL  %s: got %.9g want %.9g (err %.3g)\n", what, got, want, err);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reference algebra in double, row-vector: a point is a row, m[r*4+c], the w-producing column at c == 3.
struct M4 { double m[16]; };

static M4 Mul(const M4& a, const M4& b)
{
    M4 o;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
        {
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) acc += a.m[r * 4 + k] * b.m[k * 4 + c];
            o.m[r * 4 + c] = acc;
        }
    return o;
}

static void Apply(const double* p, const M4& m, double* out)
{
    for (int c = 0; c < 4; ++c)
    {
        double acc = 0.0;
        for (int r = 0; r < 4; ++r) acc += p[r] * m.m[r * 4 + c];
        out[c] = acc;
    }
}

static bool Invert(const M4& m, M4& out)
{
    double a[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 8; ++c) a[r][c] = c < 4 ? m.m[r * 4 + c] : (c - 4 == r ? 1.0 : 0.0);
    for (int col = 0; col < 4; ++col)
    {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-15) return false;
        if (piv != col) for (int c = 0; c < 8; ++c) { const double t = a[col][c]; a[col][c] = a[piv][c]; a[piv][c] = t; }
        const double d = a[col][col];
        for (int c = 0; c < 8; ++c) a[col][c] /= d;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) out.m[r * 4 + c] = a[r][4 + c];
    return true;
}

static M4 Identity() { M4 o = {}; o.m[0] = o.m[5] = o.m[10] = o.m[15] = 1.0; return o; }

// A rigid camera: yaw about Y, pitch about X, at position (px, py, pz); the view is its inverse. Returns the view and
// the camera's right axis in world space.
static M4 View(double yaw, double pitch, double px, double py, double pz, double right[3])
{
    const double cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch);
    // Camera axes in world space (rows of the camera-to-world rotation).
    const double R[3][3] = { { cy, 0.0, -sy }, { sy * sp, cp, cy * sp }, { sy * cp, -sp, cy * cp } };
    for (int k = 0; k < 3; ++k) right[k] = R[0][k];
    M4 v = Identity();
    // world-to-view: rotation transposed, translation -pos * R^T.
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) v.m[r * 4 + c] = R[c][r];
    const double pos[3] = { px, py, pz };
    for (int c = 0; c < 3; ++c) v.m[12 + c] = -(pos[0] * R[c][0] + pos[1] * R[c][1] + pos[2] * R[c][2]);
    return v;
}

// Projections: x scale p00 (1 / tan(half fov x)), y scale p11.
enum ProjKind { kLH, kReversed, kReversedInfinite, kRH };
static M4 Projection(ProjKind kind, double p00, double p11, double zn, double zf)
{
    M4 m = {};
    m.m[0] = p00; m.m[5] = p11;
    switch (kind)
    {
    case kLH:               m.m[10] = zf / (zf - zn); m.m[11] = 1.0; m.m[14] = -zn * zf / (zf - zn); break;
    case kReversed:         m.m[10] = zn / (zn - zf); m.m[11] = 1.0; m.m[14] = -zn * zf / (zn - zf); break;
    case kReversedInfinite: m.m[10] = 0.0;            m.m[11] = 1.0; m.m[14] = zn;                   break;
    case kRH:               m.m[10] = zf / (zn - zf); m.m[11] = -1.0; m.m[14] = zn * zf / (zn - zf); break;
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------
// The wrapper's formulas, restated (S3DWrapper10). Each mirrors one site.

// StereoState.h stereo::ShiftMatrix: column 0 += e * the w column, _41 -= e * c (16 floats, a row per register, or a
// column per register when transposed).
static void ShiftMatrix(float* f, bool transposed, float e, float c)
{
    const float m41 = -e * c;
    if (transposed) { f[0] += e * f[12]; f[1] += e * f[13]; f[2] += e * f[14]; f[3] += e * f[15] + m41; }
    else            { f[0] += e * f[3];  f[4] += e * f[7];  f[8] += e * f[11]; f[12] += e * f[15] + m41; }
}

// StereoState.h stereo::ShaderConvergence.
static float ShaderConvergence(float c, float shift)
{
    const float kMax = 1e+6f;
    if (shift == 0.f || c == 0.f) return c;
    const float sum = 1.f / c + shift;
    if (sum * c > 0.f && fabsf(sum) * kMax > 1.f) return 1.f / sum;
    return c < 0.f ? -kMax : kMax;
}

// Context11Proxy_Main.cpp ZRowOf: z_ndc = m22 + m23 / w from a clean view-projection.
static bool ZRowOf(const float* f, bool transposed, float& m22, float& m23)
{
    float z[3], w[3], z3, w3;
    if (transposed) { z[0] = f[8]; z[1] = f[9]; z[2] = f[10]; w[0] = f[12]; w[1] = f[13]; w[2] = f[14]; z3 = f[11]; w3 = f[15]; }
    else            { z[0] = f[2]; z[1] = f[6]; z[2] = f[10]; w[0] = f[3];  w[1] = f[7];  w[2] = f[11]; z3 = f[14]; w3 = f[15]; }
    const float ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if (!(ww > 1e-12f)) return false;
    m22 = (z[0] * w[0] + z[1] * w[1] + z[2] * w[2]) / ww;
    m23 = z3 - w3 * m22;
    return fabsf(m23) > 1e-9f;
}

static void ToFloat(const M4& m, bool transposed, float* f)
{
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) f[transposed ? c * 4 + r : r * 4 + c] = (float)m.m[r * 4 + c];
}

static M4 FromFloat(const float* f, bool transposed)
{
    M4 m;
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) m.m[r * 4 + c] = f[transposed ? c * 4 + r : r * 4 + c];
    return m;
}

// ---------------------------------------------------------------------------------------------------------------

static const double kPoints[][3] = {
    { 0.0, 0.0, 5.0 }, { 3.0, -1.0, 12.0 }, { -40.0, 7.0, 90.0 }, { 0.5, 0.2, 0.8 }, { 200.0, -30.0, 900.0 },
    { -2.0, 4.0, 2.5 },
};

struct Camera { double yaw, pitch, pos[3]; };
static const Camera kCameras[] = {
    { 0.0, 0.0, { 0.0, 0.0, 0.0 } }, { 0.7, -0.2, { 10.0, 2.0, -30.0 } }, { -2.4, 0.35, { -120.0, 15.0, 44.0 } },
};

struct Lens { ProjKind kind; double p00, aspect, zn, zf; };
static const Lens kLenses[] = {
    { kLH, 1.0, 16.0 / 9.0, 0.1, 1000.0 },                 // 90 degrees horizontal
    { kLH, 0.5774, 16.0 / 9.0, 0.5, 5000.0 },              // 120 degrees
    { kReversed, 2.7475, 21.0 / 9.0, 0.05, 2000.0 },       // 40 degrees, a weapon's or a zoom's
    { kReversedInfinite, 1.3032, 16.0 / 10.0, 0.25, 0.0 }, // GTA V style
    { kRH, 0.8391, 4.0 / 3.0, 1.0, 400.0 },
};

static const double kEyes[] = { 0.1, 0.05, -0.04, 0.003 };      // e = 2s in right-only mode, a negative preset's too
static const double kConvs[] = { 10.0, 0.5, 741.0, -3.0 };

// The forward patch (ShiftMatrix) of a view-projection, in both storages, against x_clip += e * (w - c); and the right
// camera it stands for: the left camera moved t = e*c/p00 along its right axis with an off-axis skew of e, whatever p00.
static void TestForwardAndCamera()
{
    for (const Camera& cam : kCameras)
        for (const Lens& lens : kLenses)
        {
            double right[3];
            const M4 V = View(cam.yaw, cam.pitch, cam.pos[0], cam.pos[1], cam.pos[2], right);
            const double p00 = lens.p00, p11 = lens.p00 * lens.aspect;
            const M4 P = Projection(lens.kind, p00, p11, lens.zn, lens.zf);
            const M4 VP = Mul(V, P);
            const double wSign = lens.kind == kRH ? -1.0 : 1.0;   // RH: w = -z_view, the camera looks down -z
            for (double e : kEyes)
                for (double c : kConvs)
                    for (int t = 0; t < 2; ++t)
                    {
                        // The game's matrix as the buffer holds it (float), before and after the patch.
                        float f[16];
                        ToFloat(VP, t == 1, f);
                        const M4 L = FromFloat(f, t == 1);
                        ShiftMatrix(f, t == 1, (float)e, (float)c);
                        const M4 R = FromFloat(f, t == 1);
                        // The right camera from the model: view moved by t along right, projection skewed by e.
                        const double off = stereo::CameraOffset((float)e, (float)c, (float)p00);
                        M4 Vr = V;
                        Vr.m[12] -= off;          // x_view_right = x_view - t
                        M4 Ps = P;
                        Ps.m[8] += e * wSign;     // x_clip += e * w through the z row (w = wSign * z_view)
                        const M4 Rcam = Mul(Vr, Ps);
                        for (const auto& pw : kPoints)
                        {
                            // Points in front of this camera: place them in view space, then back to world.
                            double pv[4] = { pw[0], pw[1], wSign * pw[2], 1.0 }, pWorld[4];
                            M4 Vi;
                            Invert(V, Vi);
                            Apply(pv, Vi, pWorld);
                            double l[4], r[4], rc[4];
                            Apply(pWorld, L, l);
                            Apply(pWorld, R, r);
                            Apply(pWorld, Rcam, rc);
                            const double want = l[0] + stereo::ForwardShift((float)e, (float)c, (float)l[3]);
                            Check("forward patch x", r[0], want, 2e-5);
                            Check("forward patch y", r[1], l[1], 1e-6);
                            Check("forward patch w", r[3], l[3], 1e-6);
                            Check("camera offset t = e*c/p00 reproduces the patch", rc[0], r[0], 1e-4);   // float storage
                            // NDC shift independent of the projection's own p00: e * (1 - c / w).
                            Check("NDC shift is e(1 - c/w) at any FoV", r[0] / r[3] - l[0] / l[3],
                                  stereo::NdcShift((float)e, (float)c, (float)(1.0 / l[3])), 1e-4);
                        }
                    }
        }
}

// The inverse patch: StereoMatrixState::PatchInverse fed (e, c, p00 = 1) inverts the forward patch exactly, for a clean
// view-projection's unprojection, and round-trips points.
static void TestInverse()
{
    StereoMatrixState state;
    for (const Camera& cam : kCameras)
        for (const Lens& lens : kLenses)
        {
            double right[3];
            const M4 V = View(cam.yaw, cam.pitch, cam.pos[0], cam.pos[1], cam.pos[2], right);
            const M4 VP = Mul(V, Projection(lens.kind, lens.p00, lens.p00 * lens.aspect, lens.zn, lens.zf));
            M4 inv, Vi;
            if (!Invert(VP, inv) || !Invert(V, Vi)) continue;
            const double wSign = lens.kind == kRH ? -1.0 : 1.0;
            for (double e : kEyes)
                for (double c : kConvs)
                    for (int t = 0; t < 2; ++t)
                    {
                        float fwd[16], ifl[16];
                        ToFloat(VP, t == 1, fwd);
                        ShiftMatrix(fwd, t == 1, (float)e, (float)c);
                        ToFloat(inv, t == 1, ifl);
                        state.PatchInverse(ifl, t == 1, (float)e, (float)c, 1.f);
                        const M4 R = FromFloat(fwd, t == 1), RI = FromFloat(ifl, t == 1);
                        for (const auto& pv : kPoints)
                        {
                            // Points in front of the camera, as anything the right eye draws is.
                            if (pv[2] < lens.zn) continue;
                            const double v[4] = { pv[0], pv[1], wSign * pv[2], 1.0 };
                            double p[4], clip[4], back[4];
                            Apply(v, Vi, p);
                            Apply(p, R, clip);
                            Apply(clip, RI, back);
                            for (int k = 0; k < 3; ++k)
                                Check("right inverse round trip", back[k] / back[3], p[k], 1e-3);
                        }
                    }
        }
}

// ViewportMatrices: a world-to-pixel matrix (viewport scale sx folded in, w scaled by wn) takes b = e*sx and
// m41 = -e*c*sx*wn; its pixel-to-world inverse takes PatchInverse(e, c*wn, sx). Pixel shift = sx * e * (1 - c/w).
static void TestViewport()
{
    StereoMatrixState state;
    const double W = 1920.0, H = 1080.0, sx = W / 2, sy = -H / 2;
    for (const Lens& lens : kLenses)
    {
        if (lens.kind == kReversedInfinite || lens.kind == kRH) continue;
        double right[3];
        const M4 VP = Mul(View(0.4, 0.1, 3.0, 1.0, -8.0, right),
                          Projection(lens.kind, lens.p00, lens.p00 * lens.aspect, lens.zn, lens.zf));
        // Clip to homogeneous pixels, row-vector (input row r's part of output c at m[r*4+c]): x' = sx*x + (W/2)*w,
        // y' = sy*y + (H/2)*w.
        M4 Vp = Identity();
        Vp.m[0] = sx; Vp.m[5] = sy; Vp.m[12] = W / 2; Vp.m[13] = H / 2;
        const double kWns[] = { 1.0, 3.5 };
        for (double wn : kWns)
        {
            M4 F = Mul(VP, Vp);
            for (double& v : F.m) v *= wn;
            M4 FI;
            Invert(F, FI);
            for (double e : kEyes)
                for (double c : kConvs)
                {
                    float f[16], fi[16];
                    ToFloat(F, false, f);
                    ToFloat(FI, false, fi);
                    const float b = (float)(e * sx), m41 = (float)(-e * c * sx * wn);
                    f[0] += b * f[3]; f[4] += b * f[7]; f[8] += b * f[11]; f[12] += b * f[15] + m41;
                    state.PatchInverse(fi, false, (float)e, (float)(c * wn), (float)sx);
                    const M4 R = FromFloat(f, false), RI = FromFloat(fi, false);
                    for (const auto& pw : kPoints)
                    {
                        double vv[4] = { pw[0], pw[1], pw[2] + 10.0, 1.0 }, l[4], r[4], back[4];
                        Apply(vv, F, l);
                        Apply(vv, R, r);
                        const double wView = l[3] / wn;
                        if (wView <= 0.0) continue;
                        Check("viewport pixel shift", r[0] / r[3] - l[0] / l[3],
                              sx * stereo::NdcShift((float)e, (float)c, (float)(1.0 / wView)), 2e-3);
                        Apply(r, RI, back);
                        for (int k = 0; k < 3; ++k) Check("viewport inverse round trip", back[k] / back[3], vv[k], 1e-3);
                    }
                }
        }
    }
}

// The z-near variants of the modified vertex shader, instruction for instruction as ShaderAnalysis modify.cpp emits them,
// in single precision as the GPU runs them: "lt" writes a mask (0xFFFFFFFF, a NaN read as a float, or 0), which
// "and ..., l(1.0)" (maskToOne) turns into 1.0 or 0.0 before it scales the shift. cb0 and cb1 as UpdateEyeInfoCB writes
// them. Returns the new x.
static float AsFloat(unsigned u) { float f; memcpy(&f, &u, sizeof f); return f; }
static unsigned AsUint(float f) { unsigned u; memcpy(&u, &f, sizeof u); return u; }
static float SmLt(float a, float b) { return AsFloat(a < b ? 0xFFFFFFFFu : 0u); }
static float SmAndOne(float m) { return AsFloat(AsUint(m) & 0x3F800000u); }

static float ZNearVariant(int method, const float r0[4], const float cb0[4], const float cb1[4], bool maskToOne)
{
    float r1x = 0.f, r1y = 0.f;
    switch (method)
    {
    case 1:
        r1x = r0[3] * cb0[2] + r0[0];                    // mad r1.x, r0.w, cb.z, r0.x
        r1x = r1x + cb0[3];                              // add r1.x, r1.x, cb.w
        r1x = -r0[0] + r1x;                              // add r1.x, -r0.x, r1.x
        r1y = SmLt(cb1[3], r0[3]);                       // lt r1.y, cb[1].w, r0.w
        if (maskToOne) r1y = SmAndOne(r1y);              // and r1.y, r1.y, l(1.0)
        return r1y * r1x + r0[0];                        // mad r0.x, r1.y, r1.x, r0.x
    case 2:
        r1y = SmLt(cb0[3], r0[3]);                       // lt r1.y, cb.w, r0.w
        if (maskToOne) r1y = SmAndOne(r1y);              // and r1.y, r1.y, l(1.0)
        r1y = r1y * cb0[0];                              // mul r1.y, r1.y, cb.x
        r1x = r0[3] + -cb0[1];                           // add r1.x, r0.w, -cb.y
        return r1x * r1y + r0[0];                        // mad r0.x, r1.x, r1.y, r0.x
    default:
        r1x = r0[0] * cb0[0] + r0[1] * cb0[1] + r0[2] * cb0[2] + r0[3] * cb0[3];   // dp4 r1.x, r0, cb
        r1x = -r0[0] + r1x;                              // add r1.x, -r0.x, r1.x
        r1y = SmLt(cb1[3], r0[3]);                       // lt r1.y, cb[1].w, r0.w
        if (maskToOne) r1y = SmAndOne(r1y);              // and r1.y, r1.y, l(1.0)
        return r1y * r1x + r0[0];                        // mad r0.x, r1.y, r1.x, r0.x
    }
}

// The modified vertex shader (ShaderAnalysis modify.cpp) fed by Context11Proxy::UpdateEyeInfoCB: each method's
// emitted arithmetic on a clip position from a real projection gives x + e * (w - c).
static void TestModifiedShaderConstants()
{
    for (const Lens& lens : kLenses)
    {
        double right[3];
        const M4 VP = Mul(View(-0.3, 0.05, 1.0, 2.0, 3.0, right),
                          Projection(lens.kind, lens.p00, lens.p00 * lens.aspect, lens.zn, lens.zf));
        float fv[16], m22, m23;
        ToFloat(VP, false, fv);
        if (!ZRowOf(fv, false, m22, m23)) { ++g_failures; printf("  FAIL  ZRowOf\n"); continue; }
        M4 Vi;
        {
            double r2[3];
            Invert(View(-0.3, 0.05, 1.0, 2.0, 3.0, r2), Vi);
        }
        const double wSign = lens.kind == kRH ? -1.0 : 1.0;
        for (double e : kEyes)
            for (double c : kConvs)
                for (const auto& pw : kPoints)
                {
                    double pv[4] = { pw[0], pw[1], wSign * pw[2], 1.0 }, pWorld[4], clip[4];
                    Apply(pv, Vi, pWorld);
                    Apply(pWorld, VP, clip);
                    const double x = clip[0], y = clip[1], z = clip[2], w = clip[3];
                    const double want = x + e * (w - c);
                    // SceneZRow's convention: z = m22 * w + m23.
                    Check("scene z row", z, m22 * w + m23, 1e-4);
                    // Method 0: dp4 x, pos, {1, 0, -e*c/m23, e*(1 + c*m22/m23)}.
                    const double k0[4] = { 1.0, 0.0, -e * c / m23, e * (1.0 + c * m22 / m23) };
                    Check("method 0 dp4", k0[0] * x + k0[1] * y + k0[2] * z + k0[3] * w, want, 1e-4);
                    // Method 1: x += w * cb.z + cb.w with {0, 0, e, -e*c}.
                    Check("method 1 mad+add", x + w * e + (-e * c), want, 1e-9);
                    // Method 2: x += (w - cb.y) * cb.x with {e, c, 0, zNear}, no squaring.
                    Check("method 2 nvidia", x + (w - c) * e, want, 1e-9);
                    // The z-near variants (methods 0 and 1 read cb[1].w, method 2 cb[0].w), as emitted: the shift only
                    // where w > ZNear, and x as it was elsewhere. Without the "and" the mask is a NaN multiplier.
                    const float zNear = 3.f;
                    const float r0[4] = { (float)x, (float)y, (float)z, (float)w };
                    const float cb[3][4] = {
                        { 1.f, 0.f, (float)(-e * c / m23), (float)(e * (1.0 + c * m22 / m23)) },
                        { 0.f, 0.f, (float)e, (float)(-e * c) },
                        { (float)e, (float)c, 0.f, zNear } };
                    const float cb1[4] = { 0.f, 0.f, 0.f, zNear };
                    for (int method = 0; method < 3; ++method)
                    {
                        // Single precision: the error is the terms' size times float epsilon (method 0's dp4 cancels).
                        const double terms = fabs(x) + (method == 0 ? fabs(cb[0][2] * z) + fabs(cb[0][3] * w)
                                                                    : fabs(e * w) + fabs(e * c));
                        const float got = ZNearVariant(method, r0, cb[method], cb1, true);
                        Check("z-near variant as emitted", got - (w > zNear ? want : x), 0.0, 1e-6 * (1.0 + terms));
                        const float raw = ZNearVariant(method, r0, cb[method], cb1, false);
                        if (w > zNear) Check("z-near: the lt mask unconverted is a NaN multiplier", raw != raw ? 1.0 : 0.0,
                                             1.0, 0.0);
                        else Check("z-near: 0 mask unconverted keeps x", raw, x, 1e-6);
                    }
                }
    }
}

// Per-shader ConvergenceShift: c' = 1 / (1/c + shift), separation unchanged; the edges.
static void TestShaderConvergence()
{
    Check("no shift", ShaderConvergence(10.f, 0.f), 10.0, 0.0);
    Check("shift moves the plane", ShaderConvergence(10.f, 0.0185f), 1.0 / (0.1 + 0.0185), 1e-6);
    Check("sum zero: largest, c's side", ShaderConvergence(10.f, -0.1f), 1e6, 0.0);
    Check("sum zero, negative c", ShaderConvergence(-4.f, 0.25f), -1e6, 0.0);
    Check("sign flip: largest, c's side", ShaderConvergence(10.f, -0.2f), 1e6, 0.0);
    Check("sign flip, negative c", ShaderConvergence(-4.f, 0.5f), -1e6, 0.0);
    Check("sum within 1/MAX of zero: largest", ShaderConvergence(10.f, -0.1f + 5e-7f), 1e6, 0.0);
    Check("negative c, no flip", ShaderConvergence(-4.f, 0.1f), 1.0 / (-0.25 + 0.1), 1e-6);
    // The shader's draws put zero parallax at c': ForwardShift(e, c', c') == 0.
    const float cs = ShaderConvergence(25.f, 0.03f);
    Check("zero parallax at c'", stereo::ForwardShift(0.1f, cs, cs), 0.0, 1e-7);
}

// StereoTexture: the right texel (sep = e, conv = c) in NVIDIA's convention reproduces the geometry's shift, and the
// view-space undo the game's pixel shader applies (x_view -= (z - conv) * sep * tanX) lands on the left eye's position.
static void TestStereoTexture()
{
    for (const Lens& lens : kLenses)
    {
        if (lens.kind == kRH) continue;
        const double p00 = lens.p00, tanX = 1.0 / p00;
        for (double e : kEyes)
            for (double c : kConvs)
                for (const auto& pv : kPoints)
                {
                    const double xv = pv[0], z = pv[2];
                    const double ndcL = p00 * xv / z;
                    const double ndcR = ndcL + stereo::NdcShift((float)e, (float)c, (float)(1.0 / z));
                    // The game's shader: clip x += sep * (w - conv), per eye; left texel zeros.
                    Check("texel: right shift", p00 * xv + e * (z - c), ndcR * z, 1e-4);
                    Check("texel: left unshifted", p00 * xv + 0.0 * (z - 0.0), ndcL * z, 1e-9);
                    // Reconstruction from the right image with the left projection, then the undo.
                    const double xr = ndcR * z / p00;
                    Check("texel: view-space undo", xr - (z - c) * e * tanX, xv, 1e-4);
                }
    }
}

// The pre-transformed paths and features whose constants are linear in stored depth: HudSceneDepth / ClipSpaceSprites
// (k.x + k.y * z_stored), the SV_Position-to-decal and RightCamera SV_Position terms (kz, k1), and the tiled light
// volumes' view-space move (rays off-axis by e/p00, camera t).
static void TestDepthLinearTerms()
{
    for (const Lens& lens : kLenses)
    {
        const M4 P = Projection(lens.kind, lens.p00, lens.p00 * lens.aspect, lens.zn, lens.zf);
        float fp[16], m22, m23;
        ToFloat(P, false, fp);
        if (!ZRowOf(fp, false, m22, m23)) continue;
        const double wSign = lens.kind == kRH ? -1.0 : 1.0;
        for (double e : kEyes)
            for (double c : kConvs)
            {
                const double b = e, m41 = -e * c;
                const double kx = b - m41 * m22 / m23, ky = m41 / m23;
                const double half = 960.0;
                const double kz = half * b * c / m23, k1 = -half * b * (1.0 + c * m22 / m23);
                for (const auto& pv : kPoints)
                {
                    const double w = pv[2];
                    const double zStored = m22 + m23 / w;   // z_ndc
                    Check("scene-depth shift k.x + k.y * z", kx + ky * zStored, stereo::NdcShift((float)e, (float)c, (float)(1.0 / w)), 1e-4);
                    // SV_Position: px_left = px_right + kz * z + k1 = px + (W/2) * b * (C/w - 1).
                    Check("SV_Position kz z + k1", kz * zStored + k1, half * b * (c / w - 1.0), 1e-2);
                    // Light volumes: right camera at t along x, rays x/z = ndc/p00 - e/p00.
                    const double p00 = lens.p00, t = stereo::CameraOffset((float)e, (float)c, (float)p00);
                    const double xv = pv[0], ndcR = p00 * xv / w + stereo::NdcShift((float)e, (float)c, (float)(1.0 / w));
                    const double xRight = w * (ndcR / p00 - e / p00);
                    Check("light volume move", xRight, xv - t, 1e-4);
                    (void)wSign;
                }
            }
    }
    // PixelRayBasis shadow origin: b*c*halfW*m0/far with far = |X|*halfW*p00 is t*m0/|X|.
    const double e = 0.07, c = 12.0, halfW = 960.0, p00 = 1.2, nx = 0.004, m0 = 0.37;
    const double far = nx * halfW * p00;
    Check("shadow-space origin", e * c * halfW * m0 / far, stereo::CameraOffset((float)e, (float)c, (float)p00) * m0 / nx, 1e-6);
}

// The legacy DX10 driver path: Dx9AB on the synthetic projection (near 1, far 1e7), T = P^-1 * S, and the modified
// shader's per-shader convergence adjustment (m31' = m31 * C'/C, m41' = m41 + m31 - m31').
static void TestLegacyDx10()
{
    const double zn = 1.0, zf = 1e7, fov = 3.14159265358979 / (3.0 + 1.0 / 3.0), aspect = 16.0 / 9.0;
    const double yScale = 1.0 / tan(fov / 2);
    M4 P = {};
    P.m[0] = yScale / aspect; P.m[5] = yScale; P.m[10] = zf / (zf - zn); P.m[11] = 1.0; P.m[14] = -zn * zf / (zf - zn);
    M4 Pi;
    Invert(P, Pi);
    const double Q = zf / (zf - zn);
    for (double e : kEyes)
        for (double c : kConvs)
        {
            float A, B;
            stereo::Dx9AB((float)e, (float)c, (float)P.m[0], (float)P.m[11], A, B);
            M4 S = P;
            for (int k = 0; k < 4; ++k) { S.m[8 + k] += A * P.m[k]; S.m[12 + k] += B * P.m[k]; }
            const M4 T = Mul(Pi, S);
            Check("legacy m31 = e*C/Q", T.m[8], e * c / Q, 1e-5);
            Check("legacy m41 = e - e*C", T.m[12], e - e * c, 1e-4);
            const double kShifts[] = { 0.0185, -0.05 };
            for (double shift : kShifts)
            {
                const float cs = ShaderConvergence((float)c, (float)shift);
                const double m31 = T.m[8], m31s = m31 * cs / c, m41s = T.m[12] + m31 - m31s;
                for (const auto& pv : kPoints)
                {
                    // A game's clip position (its own projection), the shader-only form: x += m31 z + m41 w.
                    const double w = pv[2], zg = 0.5 * w - 0.25;   // any z linear in w
                    const double got = m31s * zg + m41s * w;
                    const double want = e * (w - cs * (w - zg / Q));
                    Check("legacy per-shader convergence", got, want, 2e-4 * (1.0 + fabs(cs)));
                }
            }
        }
}

// ---------------------------------------------------------------------------------------------------------------
// Depth assist (SceneDepth11.h, DepthAssist.h, SwapChain11Proxy.cpp, StereoState.h), restated.

// Relative check for inverse distances, which span four decades.
static void CheckRel(const char* what, double got, double want, double rel)
{
    ++g_checks;
    if (!(fabs(got - want) <= rel * fabs(want) + 1e-9))
    {
        ++g_failures;
        printf("  FAIL  %s: got %.9g want %.9g (rel err %.3g)\n", what, got, want, fabs(got - want) / (fabs(want) + 1e-30));
    }
}

// The depth map SceneDepth11::FrameDepthMap builds: the z row of the scene's view-projection (ZRowOf, as the left-draw
// sample reads it), then the viewport's depth range; stored depth -> 1 / w for points the camera sees. Standard,
// standard infinite, reversed, reversed infinite and right-handed projections, under the default range, a narrowed one
// and an inverted one. The sky value at the far end.
static void TestDepthMap()
{
    struct L { ProjKind kind; bool infinite; double p00, zn, zf; };
    const L lenses[] = {
        { kLH, false, 1.0, 0.1, 1000.0 }, { kLH, true, 1.2, 0.25, 0.0 }, { kReversed, false, 2.7475, 0.05, 2000.0 },
        { kReversedInfinite, true, 1.3032, 0.25, 0.0 }, { kRH, false, 0.8391, 1.0, 400.0 },
    };
    const double ranges[][2] = { { 0.0, 1.0 }, { 0.1, 0.9 }, { 1.0, 0.0 } };
    for (const L& lens : lenses)
    {
        M4 P = Projection(lens.kind, lens.p00, lens.p00 * 16.0 / 9.0, lens.zn, lens.zf);
        if (lens.kind == kLH && lens.infinite) { P.m[10] = 1.0; P.m[14] = -lens.zn; }
        double right[3];
        const M4 V = View(0.7, -0.2, 10.0, 2.0, -30.0, right);
        const M4 VP = Mul(V, P);
        M4 Vi;
        Invert(V, Vi);
        const double wSign = lens.kind == kRH ? -1.0 : 1.0;
        for (int t = 0; t < 2; ++t)
        {
            float f[16], m22, m23;
            ToFloat(VP, t == 1, f);
            if (!ZRowOf(f, t == 1, m22, m23)) { ++g_failures; printf("  FAIL  depth map: no z row\n"); continue; }
            stereo::DepthMap ofDepth;
            if (!stereo::DepthMapFromZRow(m22, m23, ofDepth)) { ++g_failures; printf("  FAIL  depth map from z row\n"); continue; }
            for (const auto& r : ranges)
            {
                stereo::DepthMap map;
                if (!stereo::DepthMapWithDepthRange(ofDepth, (float)r[0], (float)r[1], map)) { ++g_failures; continue; }
                for (const auto& pv : kPoints)
                {
                    if (pv[2] < lens.zn || (!lens.infinite && pv[2] > lens.zf)) continue;
                    const double v[4] = { pv[0], pv[1], wSign * pv[2], 1.0 };
                    double pw[4], clip[4];
                    Apply(v, Vi, pw);
                    Apply(pw, VP, clip);
                    const double stored = r[0] + (clip[2] / clip[3]) * (r[1] - r[0]);   // the depth buffer's value
                    CheckRel("depth map: stored depth -> 1/w", stereo::DepthToInvW(map, (float)stored), 1.0 / clip[3], 1e-3);
                }
                // The sky: SceneDepth11 takes the far end (depth 1 standard, 0 reversed) when no clear was seen.
                const float farStored = m23 < 0.f ? (float)r[1] : (float)r[0];
                const double wantSky = lens.infinite ? 0.0 : 1.001 / lens.zf;
                Check("depth map: sky at the far end", stereo::SkyInvW(map, farStored), wantSky, 2e-4);
                // Reversed-Z games clear to 0, standard to 1: the cleared value is the inferred far end.
                const double clearDepth = (lens.kind == kReversed || lens.kind == kReversedInfinite) ? 0.0 : 1.0;
                Check("depth map: clear value is the far end", r[0] + clearDepth * (r[1] - r[0]), farStored, 1e-7);
                // Why the sky is the copied target's own clear (SceneDepth11 keeps one per target and frame): another
                // present-sized target cleared to the other end puts the sky at the near plane, under every point.
                const float nearStored = m23 < 0.f ? (float)r[0] : (float)r[1];
                Check("depth map: a clear at the near end is sky at the near plane",
                      stereo::SkyInvW(map, nearStored) >= 1.0 / lens.zn ? 1.0 : 0.0, 1.0, 0.0);
            }
        }
    }
}

// The convergence floor SwapChain11Proxy::DepthAssistFrame gives both loops with a depth-buffer sample
// (DepthAssistInput::minConvergence): ConvergenceFloorFromNearPlane of NearPlaneInvW of the sample's map at the depth
// range SceneDepth11::FrameDepthMap composed it with. kConvergenceNearPlaneFloor near planes in clip w, 2 * zn, for
// standard, reversed and reversed-infinite projections under the default, a narrowed and an inverted range. The
// correlator's samples (FromCorrelator) carry none, and the loops honour it.
static void TestConvergenceFloor()
{
    struct L { ProjKind kind; double p00, zn, zf; };
    const L lenses[] = { { kLH, 1.0, 0.1, 1000.0 }, { kReversed, 2.7475, 0.05, 2000.0 }, { kReversedInfinite, 1.3032, 0.25, 0.0 } };
    const double ranges[][2] = { { 0.0, 1.0 }, { 0.1, 0.9 }, { 1.0, 0.0 } };
    for (const L& lens : lenses)
    {
        float f[16], m22, m23;
        ToFloat(Projection(lens.kind, lens.p00, lens.p00 * 16.0 / 9.0, lens.zn, lens.zf), false, f);
        stereo::DepthMap ofDepth;
        if (!ZRowOf(f, false, m22, m23) || !stereo::DepthMapFromZRow(m22, m23, ofDepth))
        { ++g_failures; printf("  FAIL  convergence floor: no depth map\n"); continue; }
        for (const auto& r : ranges)
        {
            const float minZ = (float)r[0], maxZ = (float)r[1];
            stereo::DepthMap map;
            if (!stereo::DepthMapWithDepthRange(ofDepth, minZ, maxZ, map)) { ++g_failures; continue; }
            CheckRel("convergence floor: the map's near plane is 1 / zn", stereo::NearPlaneInvW(map, minZ, maxZ),
                     1.0 / lens.zn, 1e-4);
            const float floorC = stereo::ConvergenceFloorFromNearPlane(stereo::NearPlaneInvW(map, minZ, maxZ));
            CheckRel("convergence floor: 2 zn", floorC, 2.0 * lens.zn, 1e-4);
            // The nearest thing at the near plane with no budget: auto-convergence's target, zn, would be inside it.
            stereo::AutoConvergenceState st;
            stereo::UpdateAutoConvergence(st, true, 0.05f, (float)(1000.0 * lens.zn), 0.f, floorC,
                                          (float)(1.0 / lens.zn), 1.f / 60.f);
            CheckRel("convergence floor: auto-convergence's target stops at it", st.target, floorC, 1e-6);
        }
    }
    const stereo::DepthMap none = { 0.f, 0.f };
    Check("convergence floor: none without a map",
          stereo::ConvergenceFloorFromNearPlane(stereo::NearPlaneInvW(none, 0.f, 1.f)), 0.0, 0.0);
}

// SceneDepth11's reduction shader restated: one group per cell, x in [g*W/64, (g+1)*W/64) by integer division, threads
// striding by 16; the cell's max of max(0, a + b * depth) (sample 0 of a multisampled buffer). Against an independent
// per-pixel assignment, on synthetic depth: a near box on a sky cleared to the far end, a farther slab, and a buffer
// narrower than the grid (empty cells read 0).
static void ShaderGrid(const float* depth, unsigned W, unsigned H, unsigned samples, float a, float b, float* grid)
{
    for (unsigned gy = 0; gy < 36; ++gy)
        for (unsigned gx = 0; gx < 64; ++gx)
        {
            const unsigned x0 = gx * W / 64, x1 = (gx + 1) * W / 64, y0 = gy * H / 36, y1 = (gy + 1) * H / 36;
            float shared[256];
            for (unsigned ty = 0; ty < 16; ++ty)
                for (unsigned tx = 0; tx < 16; ++tx)
                {
                    float n = 0.f;
                    for (unsigned y = y0 + ty; y < y1; y += 16)
                        for (unsigned x = x0 + tx; x < x1; x += 16)
                            n = stereo::StereoMaxF(n, a + b * depth[((size_t)y * W + x) * samples]);   // sample 0
                    shared[ty * 16 + tx] = n;
                }
            for (unsigned st = 128; st > 0; st >>= 1)
                for (unsigned i = 0; i < st; ++i) shared[i] = stereo::StereoMaxF(shared[i], shared[i + st]);
            grid[gy * 64 + gx] = shared[0];
        }
}

static void TestReduction()
{
    const float zn = 0.1f, zf = 1000.f;
    const float m22 = zf / (zf - zn), m23 = -zn * zf / (zf - zn);   // standard projection, viewport 0..1
    stereo::DepthMap map;
    stereo::DepthMapFromZRow(m22, m23, map);
    const float sky = stereo::SkyInvW(map, 1.f);
    const unsigned sizes[][2] = { { 1920, 1080 }, { 333, 187 }, { 40, 20 } };
    for (const auto& sz : sizes)
    {
        const unsigned W = sz[0], H = sz[1], S = 4;
        float* depth = new float[(size_t)W * H * S];
        // Sky everywhere, a slab at w = 50 across the lower third, a box at w = 2 in the middle; sample 0 carries the
        // scene, samples 1-3 a nearer value that must be ignored.
        for (unsigned y = 0; y < H; ++y)
            for (unsigned x = 0; x < W; ++x)
            {
                double w = 0.0;
                if (y * 3 >= H * 2) w = 50.0;
                if (x * 5 >= W * 2 && x * 5 < W * 3 && y * 5 >= H * 2 && y * 5 < H * 3) w = 2.0;
                float* px = depth + ((size_t)y * W + x) * S;
                px[0] = w > 0.0 ? (float)(m22 + m23 / w) : 1.f;
                for (unsigned k = 1; k < S; ++k) px[k] = (float)(m22 + m23 / 0.2);
            }
        float grid[64 * 36], ref[64 * 36];
        ShaderGrid(depth, W, H, S, map.a, map.b, grid);
        // The reference: each pixel to the cell whose integer bounds hold it; each pixel exactly once.
        unsigned covered = 0;
        for (int i = 0; i < 64 * 36; ++i) ref[i] = 0.f;
        for (unsigned y = 0; y < H; ++y)
            for (unsigned x = 0; x < W; ++x)
            {
                int cx = -1, cy = -1, hits = 0;
                for (unsigned g = 0; g < 64; ++g) if (g * W / 64 <= x && x < (g + 1) * W / 64) { cx = (int)g; ++hits; }
                for (unsigned g = 0; g < 36; ++g) if (g * H / 36 <= y && y < (g + 1) * H / 36) { cy = (int)g; ++hits; }
                if (hits != 2) continue;
                ++covered;
                float& c = ref[cy * 64 + cx];
                c = stereo::StereoMaxF(c, stereo::StereoMaxF(0.f, map.a + map.b * depth[((size_t)y * W + x) * S]));
            }
        Check("reduction: every pixel in exactly one cell", covered, (double)W * H, 0.0);
        for (int i = 0; i < 64 * 36; ++i) Check("reduction: grid equals the per-pixel reference", grid[i], ref[i], 1e-7);
        // The statistics on it: the box is the nearest and under the centre, the sky reads as sky.
        const stereo::DepthGrid g = stereo::MakeDepthGrid(grid, 64, 36, 64, sky);
        if (W >= 64)
        {
            CheckRel("reduction: nearest is the box", stereo::NearestInvW(g, stereo::FullFrame()), 0.5, 2e-3);
            CheckRel("reduction: aim at the centre is the box", stereo::AimInvW(g, stereo::FullFrame()), 0.5, 2e-3);
            CheckRel("reduction: the slab's cells", grid[35 * 64 + 2], 1.0 / 50.0, 2e-3);
            Check("reduction: a sky cell is at or below the sky", grid[0] <= sky ? 1.0 : 0.0, 1.0, 0.0);
            Check("reduction: no sample at the sky", stereo::AimInvW(g, stereo::FullFrame(), 0.f, 0.5f, 0.1f),
                  stereo::kNoDepthSample, 0.0);
        }
        else
        {
            // 40 pixels over 64 cells: 24 columns hold no pixel and read 0.
            unsigned empty = 0;
            for (unsigned gx = 0; gx < 64; ++gx) if (gx * W / 64 == (gx + 1) * W / 64) ++empty;
            Check("reduction: empty columns", empty, 24.0, 0.0);
            for (unsigned gx = 0; gx < 64; ++gx)
                if (gx * W / 64 == (gx + 1) * W / 64) Check("reduction: an empty cell is 0", grid[gx], 0.0, 0.0);
        }
        delete[] depth;
    }
}

// DepthAssistInput::FromCorrelator: the correlator's centre disparity (right image minus left, eye pixels) drawn with
// right-eye e, back to 1/w, round trip against the forward model's pixel shift; whole-pixel results stay within a
// pixel's worth of depth; beyond the background reads as infinity.
static float FromCorrelator(int disparityPx, float eRight, float c, float W)
{
    return stereo::InvWFromDisparity((float)disparityPx, stereo::DisparityRightMinusLeft, 0.5f * eRight, c, W);
}

static const double kScreenRatios[] = { 0.05, 0.3, 0.9, 1.0, 1.6, 4.0 };
static const double kAimDistances[] = { 0.8, 2.5, 12.0, 90.0, 900.0 };

static void TestCorrelator()
{
    const float W = 1920.f;
    const float eyes[] = { 0.1f, 0.05f, 0.02f };
    const float convs[] = { 10.f, 0.5f, 741.f };
    for (float e : eyes)
        for (float c : convs)
            for (double k : kScreenRatios)   // c * invW: behind, at and in front of the screen
            {
                const float invW = (float)(k / c);
                // The right eye's pixel shift at that depth (the left eye is the game's camera).
                const double d = stereo::NdcShift(e, c, invW) * W * 0.5;
                CheckRel("correlator: exact disparity round trip",
                         stereo::InvWFromDisparity((float)d, stereo::DisparityRightMinusLeft, 0.5f * e, c, W), invW, 1e-4);
                // Whole pixels, as ShiftFinder reports: one pixel of disparity is 1 / (s W c) of c * invW.
                const int px = (int)lround(d);
                Check("correlator: whole-pixel disparity", FromCorrelator(px, e, c, W) * c, k,
                      1.0 / (0.5 * e * W) + 1e-6);
                // The sign: a left-minus-right reading is the opposite.
                CheckRel("correlator: sign convention",
                         stereo::InvWFromDisparity((float)-d, stereo::DisparityLeftMinusRight, 0.5f * e, c, W), invW, 1e-4);
            }
    Check("correlator: beyond the background is infinity", FromCorrelator(200, 0.1f, 10.f, W), 0.0, 0.0);
    Check("correlator: no separation, no sample", FromCorrelator(10, 0.f, 10.f, W), stereo::kNoDepthSample, 0.0);
}

// SwapChain11Proxy::PlaceSight: each eye image's sight offset from its undisplaced place is the shift its own camera
// gives a world point at the aim depth (left: the game's camera, 0); the screen plane before any sample; and the pair's
// disparity matches the scene's.
static void TestCrosshair()
{
    const float W = 2560.f;
    for (double e : kEyes)
        for (double c : kConvs)
        {
            if (c <= 0.0) continue;
            for (double w : kAimDistances)
            {
                const float invW = (float)(1.0 / w);
                const float left = stereo::CrosshairPixelOffset(0.f, (float)c, invW, W);
                const float right = stereo::CrosshairPixelOffset((float)e, (float)c, invW, W);
                Check("crosshair: the left eye is the game's camera", left, 0.0, 0.0);
                // The world point's right-eye shift in pixels: x_clip += e (w - c), over w, times W / 2.
                Check("crosshair: right offset is the world's disparity", right, e * (w - c) / w * W * 0.5, 1e-4);
            }
            stereo::AimDepthState aim;
            const float plane = stereo::AimDepthInvW(aim, (float)c);
            Check("crosshair: screen plane before the first sample",
                  stereo::CrosshairPixelOffset((float)e, (float)c, plane, W), 0.0, 1e-4);   // pixels
            stereo::UpdateAimDepth(aim, stereo::kNoDepthSample, (float)c, 1.f / 60.f);
            Check("crosshair: no sample keeps the screen plane", stereo::AimDepthInvW(aim, (float)c), plane, 0.0);
            stereo::UpdateAimDepth(aim, 0.25f, (float)c, 1.f / 60.f);
            Check("crosshair: the first sample is taken whole", stereo::AimDepthInvW(aim, (float)c), 0.25, 0.0);
        }
}

// StereoState.h OverlayShiftBounds, restated: the shader-side clamp of an overlay's NDC shift b * (1 - c * invW) to
// [lo, hi] is ClampOverlayShift with this backend's limits (x OverlayLimitScale(EyeRightOnly) = 2), at every depth and
// convergence, both eye signs, in front of and behind the screen.
static void OverlayShiftBounds(float b, float& lo, float& hi)
{
    const float ndc = 2.f * stereo::OverlayLimitScale(stereo::EyeRightOnly);
    const float nearLim = ndc * stereo::kOverlayLimitNear, behindLim = ndc * stereo::kOverlayLimitBehind;
    if (b < 0.f) { lo = -behindLim; hi = nearLim; }
    else         { lo = -nearLim;   hi = behindLim; }
}

static void TestOverlayClamp()
{
    const float W = 1920.f, k = stereo::OverlayLimitScale(stereo::EyeRightOnly);
    const float bs[] = { 0.1f, 0.5f, 0.003f, -0.04f, -0.6f, 0.f };
    const float convs[] = { 10.f, 0.5f, 741.f, -3.f, 0.f };
    unsigned clampedNear = 0, clampedBehind = 0;
    for (float b : bs)
        for (float c : convs)
        {
            float lo, hi;
            OverlayShiftBounds(b, lo, hi);
            for (int i = -40; i <= 400; ++i)
            {
                const float invW = (float)i * 0.01f / (c != 0.f ? fabsf(c) : 1.f) * (i < 0 ? 4.f : 1.f);
                const float shift = stereo::NdcShift(b, c, invW);
                const float shader = stereo::StereoClampF(shift, lo, hi);
                const float model = stereo::ClampOverlayShift(shift * W * 0.5f, W, c, invW, k * stereo::kOverlayLimitNear,
                                                              k * stereo::kOverlayLimitBehind) * 2.f / W;
                Check("overlay clamp: shader bounds equal ClampOverlayShift", shader, model, 1e-6);
                if (shader != shift) ++(c * invW > 1.f ? clampedNear : clampedBehind);
            }
        }
    // Both limits were exercised, and they differ: 0.15 vs 0.05 per eye-width, doubled for the one moving eye.
    Check("overlay clamp: the near limit engaged", clampedNear > 0 ? 1.0 : 0.0, 1.0, 0.0);
    Check("overlay clamp: the behind limit engaged", clampedBehind > 0 ? 1.0 : 0.0, 1.0, 0.0);
    float lo, hi;
    OverlayShiftBounds(0.1f, lo, hi);
    Check("overlay clamp: in front (NDC)", lo, -0.6, 1e-7);
    Check("overlay clamp: behind (NDC)", hi, 0.2, 1e-7);
}

// StereoState.h SceneSpriteShiftBounds, restated: a depth-tested scene sprite (ClipSpaceSprites) keeps the overlay's
// near limit in front of the screen, and behind it the shift at infinity, b: every depth from the screen to infinity
// (0 <= c * invW <= 1; invW 0 also for a sprite passed through at infinity) keeps its exact shift at any separation, and
// only a stored depth past infinity (c * invW < 0) is held at infinity's.
static void SceneSpriteShiftBounds(float b, float& lo, float& hi)
{
    const float nearLim = 2.f * stereo::OverlayLimitScale(stereo::EyeRightOnly) * stereo::kOverlayLimitNear;
    if (b < 0.f) { lo = b;        hi = nearLim; }
    else         { lo = -nearLim; hi = b; }
}

static void TestSceneSpriteClamp()
{
    const float W = 1920.f, k = stereo::OverlayLimitScale(stereo::EyeRightOnly);
    const float bs[] = { 0.1f, 0.5f, 0.003f, -0.04f, -0.6f, 0.f, 1.2f };
    const float convs[] = { 10.f, 0.5f, 741.f, -3.f, 0.f };
    unsigned clampedNear = 0;
    for (float b : bs)
        for (float c : convs)
        {
            float lo, hi;
            SceneSpriteShiftBounds(b, lo, hi);
            for (int i = -40; i <= 400; ++i)
            {
                const float invW = (float)i * 0.01f / (c != 0.f ? fabsf(c) : 1.f) * (i < 0 ? 4.f : 1.f);
                const float shift = stereo::NdcShift(b, c, invW);
                const float shader = stereo::StereoClampF(shift, lo, hi);
                if (c * invW > 1.f)
                {
                    // In front of the screen: the overlay's near limit, as ClampOverlayShift applies it.
                    const float model = stereo::ClampOverlayShift(shift * W * 0.5f, W, c, invW, k * stereo::kOverlayLimitNear,
                                                                  1e30f) * 2.f / W;
                    Check("scene sprite clamp: the near limit as the overlay's", shader, model, 1e-6);
                    if (shader != shift) ++clampedNear;
                }
                else if (c * invW >= 0.f)   // screen plane to infinity (a negative preset's invW is negative too)
                    Check("scene sprite clamp: up to infinity unclamped", shader, shift, 0.0);
                else
                    Check("scene sprite clamp: beyond the far plane held at infinity's", shader, b, 0.0);
            }
        }
    Check("scene sprite clamp: the near limit engaged", clampedNear > 0 ? 1.0 : 0.0, 1.0, 0.0);
    float lo, hi;
    SceneSpriteShiftBounds(0.5f, lo, hi);
    Check("scene sprite clamp: in front (NDC)", lo, -0.6, 1e-7);
    Check("scene sprite clamp: behind is the shift at infinity", hi, 0.5, 0.0);
    // Mode 2 / 3's pass-through sprite (k.x = b, k.y = 0) at 30% separation is not pinned to the overlay's 0.2.
    Check("scene sprite clamp: a sprite at infinity keeps b", stereo::StereoClampF(0.5f, lo, hi), 0.5, 0.0);
}

int main()
{
    printf("Dx11StereoPathTest\n");
    TestForwardAndCamera();
    TestInverse();
    TestViewport();
    TestModifiedShaderConstants();
    TestShaderConvergence();
    TestStereoTexture();
    TestDepthLinearTerms();
    TestLegacyDx10();
    TestDepthMap();
    TestConvergenceFloor();
    TestReduction();
    TestCorrelator();
    TestCrosshair();
    TestOverlayClamp();
    TestSceneSpriteClamp();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

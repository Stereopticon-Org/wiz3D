/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of the Vulkan layer's stereo paths in the clip-space model (Shared\StereoControls.h): the values
// StereoParamsUpdate writes into the stereo buffer, the constants path's right projection and matrix patches
// (Constants.cpp ApplyCamera), and the fragment and compute patches that rebuild positions (FsPatch.cpp,
// ComputeRemap.cpp), restated in double and checked against the forward model x_clip += e * (w - c) with real
// projections. Also checks what Shared\StereoMatrix.h's PatchInverse needs fed to describe the same transform, and the
// depth assist's inputs: the depth map built from the depth row Constants.cpp publishes and a viewport depth range,
// the reduction depth_reduce.comp runs and the map DepthSourceVK.cpp applies to it, where DepthAssistPresent aims under
// an edge crop, the correlator's sign and width (AutoFocusVK.cpp), the laser sight's per-eye offsets (LaserSightVK.cpp),
// that a settled depth assist publishes a bit-identical convergence (no stereo buffer write), and the depth map the
// shader path measures from both eyes' depth rows with no projection (S3DWrapperVK\DepthCalibration.h, run as is),
// and which submits of a frame the stereo values may change ahead of (S3DWrapperVK\FrameStarts.h, run as is).
// Build and run: TestsPack\VkStereoPathTest\run.bat

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <initializer_list>
#include <vector>

#include "../../Shared/StereoControls.h"
#include "../../Shared/StereoMatrix.h"
#include "../../Shared/DepthSource.h"
#include "../../Shared/CrosshairPlacement.h"
#include "../../Shared/AutoConvergence.h"
#include "../../S3DWrapperVK/LaserSightPlacement.h"
#include "../../S3DWrapperVK/DepthCalibration.h"
#include "../../S3DWrapperVK/FrameStarts.h"

static int g_failures = 0;
static int g_checks   = 0;

static void Check(bool ok, const char* what, const char* where, double got, double want)
{
    ++g_checks;
    if (ok) return;
    ++g_failures;
    if (g_failures <= 40) printf("FAIL %s [%s]: got %.9g want %.9g\n", what, where, got, want);
}

static void CheckNear(const char* what, const char* where, double got, double want, double tol)
{
    Check(fabs(got - want) <= tol * (1.0 + fabs(want)), what, where, got, want);
}

// ---------------------------------------------------------------------------------------------------------------
// Row-vector 4x4 in double, m[r*4+c], the w-producing column at c == 3 (Constants.cpp's canonical layout).
struct M4 { double m[16]; };

static M4 Identity() { M4 r = {}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0; return r; }

static M4 Mul(const M4& a, const M4& b)
{
    M4 r;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
        {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += a.m[i * 4 + k] * b.m[k * 4 + j];
            r.m[i * 4 + j] = s;
        }
    return r;
}

static void MulPoint(const double* p, const M4& m, double* out)
{
    for (int c = 0; c < 4; ++c)
    {
        double s = 0.0;
        for (int r = 0; r < 4; ++r) s += p[r] * m.m[r * 4 + c];
        out[c] = s;
    }
}

static bool Invert(const M4& a, M4& out)
{
    double w[4][8];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { w[i][j] = a.m[i * 4 + j]; w[i][j + 4] = (i == j) ? 1.0 : 0.0; }
    for (int col = 0; col < 4; ++col)
    {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) if (fabs(w[r][col]) > fabs(w[piv][col])) piv = r;
        if (fabs(w[piv][col]) < 1e-15) return false;
        if (piv != col) for (int j = 0; j < 8; ++j) { double t = w[col][j]; w[col][j] = w[piv][j]; w[piv][j] = t; }
        const double inv = 1.0 / w[col][col];
        for (int j = 0; j < 8; ++j) w[col][j] *= inv;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col) continue;
            const double f = w[r][col];
            if (f != 0.0) for (int j = 0; j < 8; ++j) w[r][j] -= f * w[col][j];
        }
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) out.m[i * 4 + j] = w[i][j + 4];
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Projections as games build them (row-vector). `s` is the sign of w against view z (w_clip = s * z_view): +1 for a
// left-handed camera looking down +z, -1 for a right-handed one looking down -z. View +x is camera right in both.
struct Proj { const char* name; M4 P; double s; double p00; };

static Proj PerspectiveLH(double p00, double p11, double n, double f)   // D3D, depth 0..1
{
    Proj p = { "D3D LH", {}, 1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = p11;
    p.P.m[10] = f / (f - n); p.P.m[11] = 1.0; p.P.m[14] = -n * f / (f - n);
    return p;
}

static Proj PerspectiveGL(double p00, double p11, double n, double f)   // OpenGL RH, depth -1..1
{
    Proj p = { "GL RH", {}, -1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = p11;
    p.P.m[10] = -(f + n) / (f - n); p.P.m[11] = -1.0; p.P.m[14] = -2.0 * f * n / (f - n);
    return p;
}

static Proj VulkanFlippedY(double p00, double p11, double n, double f)  // Vulkan RH, y down, depth 0..1
{
    Proj p = { "Vulkan RH flipped Y", {}, -1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = -p11;
    p.P.m[10] = f / (n - f); p.P.m[11] = -1.0; p.P.m[14] = n * f / (n - f);
    return p;
}

static Proj ReversedInfiniteRH(double p00, double p11, double n)       // reversed-Z, infinite far, RH, y down
{
    Proj p = { "reversed-Z infinite RH", {}, -1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = -p11;
    p.P.m[10] = 0.0; p.P.m[11] = -1.0; p.P.m[14] = n;
    return p;
}

static Proj ReversedInfiniteLHJittered(double p00, double p11, double n)   // reversed-Z, infinite, LH, TAA jitter
{
    Proj p = { "reversed-Z infinite LH jittered", {}, 1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = p11;
    p.P.m[8] = 0.00031; p.P.m[9] = -0.00017;
    p.P.m[10] = 0.0; p.P.m[11] = 1.0; p.P.m[14] = n;
    return p;
}

// A rigid camera: world -> view, row-vector (rotation about y then x, then the position taken off).
static M4 View(double yaw, double pitch, const double* pos, M4* camToWorld)
{
    const double cy = cos(yaw), sy = sin(yaw), cp = cos(pitch), sp = sin(pitch);
    // Camera axes in world space: right, up, forward (rows of the camera-to-world rotation).
    const double right[3] = { cy, 0.0, -sy };
    const double fwd0[3]  = { sy, 0.0, cy };
    const double up[3]    = { -sp * fwd0[0], cp, -sp * fwd0[2] };
    const double fwd[3]   = { cp * fwd0[0], sp, cp * fwd0[2] };
    M4 c = Identity();
    for (int i = 0; i < 3; ++i) { c.m[0 * 4 + i] = right[i]; c.m[1 * 4 + i] = up[i]; c.m[2 * 4 + i] = fwd[i]; c.m[12 + i] = pos[i]; }
    if (camToWorld) *camToWorld = c;
    M4 v;
    Invert(c, v);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// The layer, restated.

// StereoParamsUpdate: the right eye's stereo buffer (members sep, conv, wMin, eye, fsSep) from the frame record.
struct Ubo { double sep, conv, wMin, eye, fsSep; double p00; };

static Ubo StereoBuffer(double separation, double convergence, bool active, double cameraP00, double vkSeparationScale,
                        double nearClamp)
{
    float eL, eR;
    wiz3d::stereo::EyeSeparations((float)separation, wiz3d::stereo::EyeRightOnly, eL, eR);
    Ubo u;
    u.sep  = active ? 2.0 * separation : 0.0;
    u.conv = convergence;                                  // either sign, no clamp
    u.wMin = (nearClamp > 0.0 && convergence > 0.0) ? nearClamp * convergence : 0.0;
    u.p00  = cameraP00 > 0.0 ? cameraP00 : (vkSeparationScale > 0.0 ? vkSeparationScale : 0.0);
    u.eye  = u.p00 > 0.0 ? u.sep * u.conv / u.p00 : 0.0;
    u.fsSep = u.sep;
    Check(!active || (eL == 0.f && fabs(eR - u.sep) <= 1e-6 * (1.0 + fabs(u.sep))), "right-only eye mode gives e = 2s",
          "StereoBuffer", eR, u.sep);
    return u;
}

// The vertex patch: x += sep * (max(w, wMin) - conv).
static void ShaderShift(double* clip, const Ubo& u)
{
    const double w = (u.wMin > 0.0 && clip[3] < u.wMin) ? u.wMin : clip[3];
    clip[0] += u.sep * (w - u.conv);
}

// ApplyCamera's K_P: P' = P with m[8] += sep * s, m[12] -= sep * conv.
static M4 RightProjection(const Proj& p, double sep, double conv)
{
    M4 r = p.P;
    r.m[8]  += sep * p.s;
    r.m[12] -= sep * conv;
    return r;
}

// ---------------------------------------------------------------------------------------------------------------

static const double kSeparations[] = { 0.05, 0.15, -0.05, 0.0 };
static const double kConvergences[] = { 10.0, 0.5, 741.0, -10.0, 0.0 };
static const double kDepths[] = { 0.11, 0.7, 3.0, 10.0, 55.0, 741.0, 1e5 };

// A view-space point at depth d (w = d) and lateral offsets.
static void ViewPoint(const Proj& p, double d, double x, double y, double* v)
{
    v[0] = x; v[1] = y; v[2] = p.s * d; v[3] = 1.0;
}

// 1. The shader path and the constants path move a point by the same clip shift, and it is the model's.
static void TestShaderVsConstants(const Proj& p)
{
    for (double s : kSeparations)
        for (double c : kConvergences)
        {
            const Ubo u = StereoBuffer(s, c, true, p.p00, 1.0, 0.0);
            const M4 Pr = RightProjection(p, u.sep, u.conv);
            for (double d : kDepths)
            {
                double v[4], left[4], viaShader[4], viaConst[4];
                ViewPoint(p, d, 0.37 * d, -0.21 * d, v);
                MulPoint(v, p.P, left);
                memcpy(viaShader, left, sizeof(left));
                ShaderShift(viaShader, u);
                MulPoint(v, Pr, viaConst);
                for (int k = 0; k < 4; ++k)
                    CheckNear("shader path == constants path", p.name, viaConst[k], viaShader[k], 1e-12);
                CheckNear("clip shift is e * (w - c)", p.name, viaConst[0] - left[0], u.sep * (left[3] - c), 1e-12);
                CheckNear("w is the view depth", p.name, left[3], d, 1e-12);
                // The shared header, in float.
                const float model = wiz3d::stereo::ForwardShift((float)u.sep, (float)c, (float)left[3]);
                CheckNear("== StereoControls ForwardShift", p.name, viaConst[0] - left[0], model, 2e-5);
                const float ndc = wiz3d::stereo::NdcShift((float)u.sep, (float)c, (float)(1.0 / left[3]));
                CheckNear("ndc shift == StereoControls NdcShift", p.name, viaConst[0] / viaConst[3] - left[0] / left[3], ndc, 2e-5);
            }
        }
}

// 2. A world-to-clip matrix patched as M*K and a clip-to-world one as K^-1*M (K = P^-1 P'), against the camera.
static void TestMatrixPatches(const Proj& p)
{
    const double pos[3] = { 12.5, -3.0, 40.0 };
    M4 camToWorld;
    const M4 V = View(0.6, -0.25, pos, &camToWorld);
    const M4 M = Mul(V, p.P);
    M4 Minv, Pinv;
    Invert(M, Minv);
    Invert(p.P, Pinv);
    for (double c : { 10.0, -10.0, 0.5 })
    {
        const Ubo u = StereoBuffer(0.05, c, true, p.p00, 1.0, 0.0);
        const M4 Pr = RightProjection(p, u.sep, u.conv);
        const M4 K = Mul(Pinv, Pr);
        M4 Kinv;
        Invert(K, Kinv);
        const M4 toClip = Mul(M, K), fromClip = Mul(Kinv, Minv);
        for (double d : kDepths)
        {
            if (d > 1e4) continue;
            double v[4], world[4], want[4], got[4], back[4];
            ViewPoint(p, d, -0.4 * d, 0.3 * d, v);
            MulPoint(v, camToWorld, world);
            MulPoint(v, Pr, want);
            MulPoint(world, toClip, got);
            for (int k = 0; k < 4; ++k) CheckNear("toClip M*K == V*P'", p.name, got[k], want[k], 1e-9);
            MulPoint(got, fromClip, back);
            for (int k = 0; k < 3; ++k) CheckNear("fromClip K^-1*M round trip", p.name, back[k] / back[3], world[k] / world[3], 1e-8);
        }
    }
}

// 3. The right camera displaced by eye = e*c/P00 along camera right, its projection skewed by e alone, sees every
// point where the forward shift puts it. This is the camera every world-space patch assumes.
static void TestCameraOffset(const Proj& p)
{
    for (double s : kSeparations)
        for (double c : kConvergences)
        {
            const Ubo u = StereoBuffer(s, c, true, p.p00, 1.0, 0.0);
            CheckNear("eye == StereoControls CameraOffset", p.name, u.eye,
                      u.p00 > 0 ? wiz3d::stereo::CameraOffset((float)u.sep, (float)c, (float)u.p00) : 0.0, 2e-5);
            M4 skew = p.P;
            skew.m[8] += u.sep * p.s;
            for (double d : kDepths)
            {
                double v[4], vr[4], left[4], right[4];
                ViewPoint(p, d, 0.11 * d, 0.05 * d, v);
                memcpy(vr, v, sizeof(v));
                vr[0] -= u.eye;
                MulPoint(v, p.P, left);
                MulPoint(vr, skew, right);
                CheckNear("displaced camera + skew == forward shift (ndc)", p.name,
                          right[0] / right[3], left[0] / left[3] + u.sep * (1.0 - c / left[3]), 1e-12);
            }
        }
}

// 4. Positions rebuilt for the right eye from its own pixel and depth land on the true point:
//    K_RayBasis (z column - e*cx, packed origin + e*c*cx), K_UnitBasis (jitter.x - e, origin + e*c*tanX*right),
//    FsPatch rule 1 / PatchScreenRayPositionFS (left ray * z + right * eye * (1 - z/conv)),
//    PatchEyeRaysCS (rows.(ndc.x - sep, ndc.y, 1) * z + sep*conv*column 0), and a view direction at infinity
//    (PatchViewRayFS: ndc.x - fsSep).
static void TestReconstruction(const Proj& p)
{
    const double pos[3] = { -7.0, 2.0, 15.0 };
    M4 camToWorld;
    View(-0.4, 0.15, pos, &camToWorld);
    const double* right = &camToWorld.m[0];
    const double* up    = &camToWorld.m[4];
    const double* fwd   = &camToWorld.m[8];      // view +z; the camera looks along s * fwd
    const double p00 = p.p00, p11 = fabs(p.P.m[5]);
    for (double c : { 10.0, 0.5, 741.0, -10.0, 0.0 })
    {
        const Ubo u = StereoBuffer(0.05, c, true, p00, 1.0, 0.0);
        const double e = u.sep;
        for (double d : kDepths)
        {
            if (d > 1e4) continue;
            // The true point, its left-eye ndc and the right eye's (the forward model).
            const double ndcLx = 0.23, ndcY = -0.31;
            const double vx = ndcLx * d / p00, vy = ndcY * d / p11;
            double X[3];
            for (int i = 0; i < 3; ++i) X[i] = pos[i] + vx * right[i] + vy * up[i] + p.s * d * fwd[i];
            const double ndcRx = ndcLx + e * (1.0 - c / d);
            // Ray basis R = [cx cy cz], ray = R * (ndc.x, ndc.y, 1), pos = origin + ray * d.
            double cx[3], cy[3], cz[3];
            for (int i = 0; i < 3; ++i) { cx[i] = right[i] / p00; cy[i] = up[i] / p11; cz[i] = p.s * fwd[i]; }
            {
                double got[3];
                for (int i = 0; i < 3; ++i)
                {
                    const double origin = pos[i] + e * c * cx[i];
                    const double czr = cz[i] - e * cx[i];
                    got[i] = origin + d * (ndcRx * cx[i] + ndcY * cy[i] + czr);
                }
                for (int i = 0; i < 3; ++i) CheckNear("K_RayBasis rebuilds the point", p.name, got[i], X[i], 1e-10);
            }
            // Unit camera block: ray = ((ndc.x + jx) * tanX) * right + (ndc.y * tanY) * up + forward.
            {
                const double tanX = 1.0 / p00, tanY = 1.0 / p11, jx = 0.0007;
                const double ndcRxJ = ndcRx - jx;            // the jittered draw's pixel, read back with its jitter
                double got[3];
                for (int i = 0; i < 3; ++i)
                {
                    const double origin = pos[i] + e * c * tanX * right[i];
                    got[i] = origin + d * ((ndcRxJ + (jx - e)) * tanX * right[i] + ndcY * tanY * up[i] + p.s * fwd[i]);
                }
                for (int i = 0; i < 3; ++i) CheckNear("K_UnitBasis rebuilds the point", p.name, got[i], X[i], 1e-10);
            }
            // A pinned pass with the left camera's rows: ray(ndc_r) * z + right * eye * (1 - z / conv).
            if (c != 0.0)
            {
                double got[3];
                const double k = u.eye * (1.0 - d / c);
                for (int i = 0; i < 3; ++i)
                    got[i] = pos[i] + d * (ndcRx * cx[i] + ndcY * cy[i] + cz[i]) + right[i] * k;
                for (int i = 0; i < 3; ++i) CheckNear("FS eye*right*(1 - z/conv) rebuilds the point", p.name, got[i], X[i], 1e-10);
            }
            // PatchEyeRaysCS: the right run's ray at ndc.x - sep, its origin sep*conv*column 0 (column 0 = cx).
            {
                double got[3];
                for (int i = 0; i < 3; ++i)
                    got[i] = pos[i] + d * ((ndcRx - u.sep) * cx[i] + ndcY * cy[i] + cz[i]) + u.sep * u.conv * cx[i];
                for (int i = 0; i < 3; ++i) CheckNear("PatchEyeRaysCS rebuilds the point", p.name, got[i], X[i], 1e-10);
                // ComputeRemap's eye: the right camera sits sep*conv*column 0 away, which is eye along right.
                for (int i = 0; i < 3; ++i) CheckNear("ComputeRemap eye == eye * right", p.name, u.sep * u.conv * cx[i], u.eye * right[i], 1e-12);
            }
        }
        // A direction (a point at infinity) is seen at ndc_l + e: read at ndc_r - fsSep it is the left's direction.
        CheckNear("PatchViewRayFS: far-field shift is fsSep", p.name, wiz3d::stereo::NdcShift((float)u.sep, (float)c, 0.f), u.fsSep, 1e-6);
    }
}

// 5. A stand-in P00 that is not the camera's moves only the world-space edits, never the forward shift.
static void TestStandIn(const Proj& p)
{
    const Ubo cam = StereoBuffer(0.05, 10.0, true, p.p00, 1.2063, 0.0);
    const Ubo standIn = StereoBuffer(0.05, 10.0, true, 0.0, 1.2063, 0.0);
    const Ubo none = StereoBuffer(0.05, 10.0, true, 0.0, 0.0, 0.0);
    CheckNear("stand-in leaves sep", p.name, standIn.sep, cam.sep, 0.0);
    CheckNear("stand-in leaves conv", p.name, standIn.conv, cam.conv, 0.0);
    CheckNear("stand-in eye uses VKSeparationScale", p.name, standIn.eye, standIn.sep * 10.0 / 1.2063, 1e-12);
    CheckNear("no P00: no eye (world-space edits skipped)", p.name, none.eye, 0.0, 0.0);
    const Ubo off = StereoBuffer(0.05, 10.0, false, p.p00, 1.0, 0.0);
    CheckNear("stereo off: no shift", p.name, off.sep, 0.0, 0.0);
    CheckNear("stereo off: no eye", p.name, off.eye, 0.0, 0.0);
    const Ubo neg = StereoBuffer(0.05, -10.0, true, p.p00, 1.0, 0.25);
    CheckNear("negative convergence passes through", p.name, neg.conv, -10.0, 0.0);
    CheckNear("negative convergence: no near clamp", p.name, neg.wMin, 0.0, 0.0);
}

// 6. Shared\StereoMatrix.h's PatchInverse describes the same transform when fed (eyeShift = e, conv = c, p00 = 1),
// or (e, c) with no camera scale cached: its b is then e, the clip separation, with no projection scale.
static void TestStereoMatrixInputs(const Proj& p)
{
    const double pos[3] = { 3.0, 1.5, -8.0 };
    M4 camToWorld;
    const M4 V = View(1.1, 0.2, pos, &camToWorld);
    const M4 M = Mul(V, p.P);
    M4 Minv;
    Invert(M, Minv);
    for (double c : { 10.0, -10.0, 0.5, 0.0 })
    {
        const Ubo u = StereoBuffer(0.05, c, true, p.p00, 1.0, 0.0);
        const M4 Pr = RightProjection(p, u.sep, u.conv);
        const M4 Mr = Mul(V, Pr);
        M4 MrInv;
        Invert(Mr, MrInv);
        for (int variant = 0; variant < 2; ++variant)
            for (int transposed = 0; transposed < 2; ++transposed)
            {
                float f[16];
                for (int r = 0; r < 4; ++r)
                    for (int k = 0; k < 4; ++k)
                        f[transposed ? k * 4 + r : r * 4 + k] = (float)Minv.m[r * 4 + k];
                wiz3d::StereoMatrixState st;      // projXScale 0: EyeShiftB(e) == e
                if (variant == 0) st.PatchInverse(f, transposed != 0, (float)u.sep, (float)u.conv, 1.f);
                else              st.PatchInverse(f, transposed != 0, (float)u.sep, (float)u.conv);
                float canon[16];
                wiz3d::CanonicalizeMat4(f, transposed != 0, canon);
                double scale = 0.0;
                for (int i = 0; i < 16; ++i) scale = fmax(scale, fabs(MrInv.m[i]));
                for (int i = 0; i < 16; ++i)
                    CheckNear("PatchInverse(e, c, 1) == (V*P')^-1", p.name, canon[i] / scale, MrInv.m[i] / scale, 2e-5);
                // Round trip through the right eye's clip space, against the same round trip through the game's own
                // float inverse and the left eye's clip space (a float inverse of a projection loses depth precision
                // far from the near plane whatever is patched).
                M4 got, base;
                for (int i = 0; i < 16; ++i) { got.m[i] = canon[i]; base.m[i] = (float)Minv.m[i]; }
                for (double d : { 0.7, 10.0, 300.0 })
                {
                    double v[4], world[4], clip[4], back[4], clipL[4], backL[4];
                    ViewPoint(p, d, 0.2 * d, -0.1 * d, v);
                    MulPoint(v, camToWorld, world);
                    MulPoint(world, Mr, clip);
                    MulPoint(clip, got, back);
                    MulPoint(world, M, clipL);
                    MulPoint(clipL, base, backL);
                    for (int k = 0; k < 3; ++k)
                    {
                        const double err = fabs(back[k] / back[3] - world[k]);
                        const double baseErr = fabs(backL[k] / backL[3] - world[k]);
                        Check(err <= 4.0 * baseErr + 2e-5 * (1.0 + fabs(world[k])), "PatchInverse round trip", p.name, err, baseErr);
                    }
                }
            }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The depth assist's inputs (DepthSourceVK.cpp, Constants.cpp's published depth row, AutoFocusVK.cpp's correlator,
// LaserSightVK.cpp's placement), restated.

static Proj VulkanReversedFinite(double p00, double p11, double n, double f)   // reversed-Z, finite far, RH, y down
{
    Proj p = { "Vulkan RH reversed finite", {}, -1.0, p00 };
    p.P.m[0] = p00; p.P.m[5] = -p11;
    p.P.m[10] = n / (f - n); p.P.m[11] = -1.0; p.P.m[14] = n * f / (f - n);
    return p;
}

// Constants.cpp ApplyCamera: the depth row it publishes, depth = (s * m[10]) + m[14] / w, in float.
static void PublishedZRow(const Proj& p, float* m22, float* m23)
{
    const float s = p.P.m[11] > 0.0 ? 1.f : -1.f;
    *m22 = s * (float)p.P.m[10];
    *m23 = (float)p.P.m[14];
}

// The depth buffer's value for a view point: the projection's depth after the divide through the viewport's range,
// rounded to the float a D32 buffer stores.
static float StoredDepth(const Proj& p, double d, double minZ, double maxZ)
{
    double v[4], clip[4];
    ViewPoint(p, d, 0.31 * d, 0.17 * d, v);
    MulPoint(v, p.P, clip);
    return (float)(minZ + clip[2] / clip[3] * (maxZ - minZ));
}

struct ViewportRange { double mn, mx; };
static const ViewportRange kRanges[] = { { 0.0, 1.0 }, { 0.1, 0.9 }, { 0.95, 0.05 }, { 0.25, 0.75 } };

// 7. The map built from the published row and a viewport depth range returns 1/w for projected points, for standard,
// reversed and infinite reversed projections (flipped Y included), and its sky threshold is the far plane's.
static void TestDepthMap(const Proj& p, double n, double f)
{
    using namespace wiz3d::stereo;
    float m22, m23;
    PublishedZRow(p, &m22, &m23);
    DepthMap ofDepth;
    Check(DepthMapFromZRow(m22, m23, ofDepth), "depth map from the published row", p.name, 0, 1);
    for (const ViewportRange& r : kRanges)
    {
        DepthMap map;
        Check(DepthMapWithDepthRange(ofDepth, (float)r.mn, (float)r.mx, map), "depth map with the viewport range", p.name, 0, 1);
        // The float error of a + b * stored, stored itself rounded: a few ulps of the terms.
        const double ulps = 8.0 * 1.1920929e-7 * (fabs(map.a) + fabs(map.b));
        for (double d : { n * 1.001, 0.7, 3.0, 10.0, 55.0, 741.0, 1e4, 1e5 })
        {
            if (d < n || (f > 0.0 && d > f * 0.999)) continue;
            const float stored = StoredDepth(p, d, r.mn, r.mx);
            const double got = DepthToInvW(map, stored);
            Check(fabs(got - 1.0 / d) <= ulps + 1e-5 / d, "invW = a + b * stored is 1/w", p.name, got, 1.0 / d);
        }
        // Cleared depth sits at the far end of the range: the smaller invW of its two ends.
        const float a = DepthToInvW(map, (float)r.mn), b = DepthToInvW(map, (float)r.mx);
        const float sky = SkyInvW(map, a < b ? (float)r.mn : (float)r.mx);
        const double want = f > 0.0 ? 1.0 / f : 0.0;
        Check(fabs(sky / 1.001 - want) <= ulps + 1e-6 * want, "sky threshold is 1/far (0 when infinite)", p.name, sky, want);
    }
}

// depth_reduce.comp, restated: per cell of a 64 x 36 grid over the render area, (min, max) stored depth, by an 8 x 8
// group whose threads stride the cell and reduce in shared memory.
static const int kGW = 64, kGH = 36;
static void ReduceRestated(const std::vector<float>& depth, int W, int ox, int oy, int ex, int ey, std::vector<float>& cells)
{
    cells.assign(kGW * kGH * 2, 0.f);
    for (unsigned cy = 0; cy < (unsigned)kGH; ++cy)
        for (unsigned cx = 0; cx < (unsigned)kGW; ++cx)
        {
            const int x0 = ox + (int)((cx * (unsigned)ex) / kGW), x1 = ox + (int)(((cx + 1) * (unsigned)ex) / kGW);
            const int y0 = oy + (int)((cy * (unsigned)ey) / kGH), y1 = oy + (int)(((cy + 1) * (unsigned)ey) / kGH);
            float red[64][2];
            for (int ty = 0; ty < 8; ++ty)
                for (int tx = 0; tx < 8; ++tx)
                {
                    float mn = 3.0e38f, mx = -3.0e38f;
                    for (int y = y0 + ty; y < y1; y += 8)
                        for (int x = x0 + tx; x < x1; x += 8)
                        {
                            const float dz = depth[(size_t)y * W + x];
                            mn = fminf(mn, dz);
                            mx = fmaxf(mx, dz);
                        }
                    red[ty * 8 + tx][0] = mn; red[ty * 8 + tx][1] = mx;
                }
            for (int s = 32; s > 0; s >>= 1)
                for (int l = 0; l < s; ++l)
                {
                    red[l][0] = fminf(red[l][0], red[l + s][0]);
                    red[l][1] = fmaxf(red[l][1], red[l + s][1]);
                }
            cells[(cy * kGW + cx) * 2] = red[0][0];
            cells[(cy * kGW + cx) * 2 + 1] = red[0][1];
        }
}

// DepthSourcePresent: a cell's invW is the larger of the map at its two extremes; none below 0.
static float CellInvW(const wiz3d::stereo::DepthMap& map, float mn, float mx)
{
    if (!(mx >= mn)) return 0.f;
    float v = fmaxf(wiz3d::stereo::DepthToInvW(map, mn), wiz3d::stereo::DepthToInvW(map, mx));
    return (wiz3d::stereo::StereoIsFinite(v) && v >= 0.f) ? v : 0.f;
}

// Layer.h's EdgeCropSpan, restated: the columns the side-by-side composite shows of each W-wide eye, as the fractions
// DepthAssistPresent lays "nearest" out on.
static wiz3d::stereo::FrameRect DisplayedSpan(float sep, int W, float mult)
{
    int crop = 0;
    if (mult > 0.f && W > 0)
    {
        crop = (int)(fabsf(sep) * (float)W * 0.5f * mult + 0.5f);
        if (crop > W / 4) crop = W / 4;
    }
    const int x0 = sep < 0.f ? 0 : crop, x1 = sep < 0.f ? W - crop : W;
    return wiz3d::stereo::MakeFrameRect((float)x0 / (float)W, 0.f, (float)x1 / (float)W, 1.f);
}

// 8a. With an edge crop the displayed span's centre is off the eye image's: the aim, which follows the game's crosshair
// and the laser sight at the image's centre, reads there, not at the span's centre.
static void TestAimUnderCrop()
{
    using namespace wiz3d::stereo;
    const int W = 1920;
    std::vector<float> cells(kGW * kGH, 0.1f);
    for (int y = kGH / 2 - 1; y <= kGH / 2; ++y)
        for (int x = kGW / 2 - 1; x <= kGW / 2; ++x) cells[y * kGW + x] = 0.5f;   // a thin post under the centre
    const DepthGrid grid = MakeDepthGrid(cells.data(), kGW, kGH, kGW, 0.f);
    for (float sep : { 0.2f, -0.2f })
    {
        const FrameRect displayed = DisplayedSpan(sep, W, 1.f);
        Check(fabsf(0.5f * (displayed.x0 + displayed.x1) - 0.5f) * W > 90.f, "the crop moves the span's centre", "aim",
              0.5 * (displayed.x0 + displayed.x1) * W, 0.5 * W);
        CheckNear("aim at the eye image's centre is the post", "aim", AimInvW(grid, FullFrame()), 0.5, 1e-6);
        CheckNear("aim at the span's centre would miss it", "aim", AimInvW(grid, displayed), 0.1, 1e-6);
    }
}

// 8. The reduction on a synthetic scene: every pixel of the render area in exactly one cell, each cell's invW the
// largest of its pixels', and the statistics find the near object and what is under the aim.
static void TestReduction(const Proj& p, double n, double f, const ViewportRange& r)
{
    using namespace wiz3d::stereo;
    const int W = 1001, H = 571, ox = 7, oy = 3, ex = 990, ey = 557;
    const double boxDepth = 2.5, wallDepth = 40.0;
    (void)f;
    // The far end of the range is what a cleared buffer holds.
    float m22, m23;
    PublishedZRow(p, &m22, &m23);
    DepthMap ofDepth, map;
    DepthMapFromZRow(m22, m23, ofDepth);
    DepthMapWithDepthRange(ofDepth, (float)r.mn, (float)r.mx, map);
    const float endA = DepthToInvW(map, (float)r.mn), endB = DepthToInvW(map, (float)r.mx);
    const float cleared = endA < endB ? (float)r.mn : (float)r.mx;
    std::vector<float> depth((size_t)W * H, cleared);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            float& z = depth[(size_t)y * W + x];
            if (y > H / 2) z = StoredDepth(p, wallDepth * (1.0 + 2.0 * (H - y) / H), r.mn, r.mx);   // ground, receding
            if (x > W / 3 && x < W / 3 + 250 && y > H / 4 && y < H / 4 + 300) z = StoredDepth(p, wallDepth, r.mn, r.mx);
            if (x >= W / 2 - 80 && x < W / 2 + 80 && y >= H / 2 - 50 && y < H / 2 + 50) z = StoredDepth(p, boxDepth, r.mn, r.mx);
        }
    depth[(size_t)20 * W + 30] = StoredDepth(p, n * 1.5, r.mn, r.mx);   // one hot pixel near the camera
    std::vector<float> mm;
    ReduceRestated(depth, W, ox, oy, ex, ey, mm);
    std::vector<float> cells(kGW * kGH), brute(kGW * kGH, 0.f);
    std::vector<int> hits((size_t)W * H, 0);
    for (int i = 0; i < kGW * kGH; ++i) cells[i] = CellInvW(map, mm[2 * i], mm[2 * i + 1]);
    for (int cy = 0; cy < kGH; ++cy)
        for (int cx = 0; cx < kGW; ++cx)
        {
            const int x0 = ox + cx * ex / kGW, x1 = ox + (cx + 1) * ex / kGW, y0 = oy + cy * ey / kGH, y1 = oy + (cy + 1) * ey / kGH;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                {
                    ++hits[(size_t)y * W + x];
                    float v = DepthToInvW(map, depth[(size_t)y * W + x]);
                    if (!(v >= 0.f)) v = 0.f;
                    brute[cy * kGW + cx] = fmaxf(brute[cy * kGW + cx], v);
                }
        }
    int wrong = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const bool inArea = x >= ox && x < ox + ex && y >= oy && y < oy + ey;
            if (hits[(size_t)y * W + x] != (inArea ? 1 : 0)) ++wrong;
        }
    Check(wrong == 0, "every render-area pixel in exactly one cell", p.name, wrong, 0);
    int differ = 0;
    for (int i = 0; i < kGW * kGH; ++i) if (cells[i] != brute[i]) ++differ;
    Check(differ == 0, "cell invW == max of its pixels' a + b * depth", p.name, differ, 0);

    const float skyInvW = SkyInvW(map, cleared);
    const DepthGrid grid = MakeDepthGrid(cells.data(), kGW, kGH, kGW, skyInvW);
    // AutoFocusVK's DepthAssistPresent: "nearest" over the displayed span (VKEdgeCrop 1 at e = 0.1), the aim at the
    // eye image's centre.
    const FrameRect displayed = DisplayedSpan(0.1f, W, 1.f);
    const float nearest = NearestInvW(grid, displayed);
    CheckNear("nearest is the box, not the hot pixel", p.name, nearest, 1.0 / boxDepth, 2e-3);
    const float aim = AimInvW(grid, FullFrame(), EyeSampleOffset(0.f, 10.f, 0.1f));
    CheckNear("aim (centre, left eye: no offset) is the box", p.name, aim, 1.0 / boxDepth, 2e-3);
    // The top-left corner is cleared sky: no aim sample there.
    const float sky = AimInvW(grid, FullFrame(), 0.f, 0.02f, 0.02f);
    Check(!IsDepthSample(sky) || sky > 1.f, "sky is no aim sample", p.name, sky, kNoDepthSample);
}

// ShiftFinder::summarizeDeltas and its minimum, restated: the left frame (F wide, centred) slid over the right strip
// (S wide, centred); the shift is the index of the best match less half the search range.
static int CorrelatorShift(const std::vector<int>& left, const std::vector<int>& right, int W, int F, int S)
{
    const int H = (S - F) / 2;
    const int l0 = (W - F) / 2, r0 = (W - S) / 2;
    long best = -1;
    int shift = 0;
    for (int i = -H; i <= H; ++i)
    {
        long diff = 0;
        for (int k = 0; k < F; ++k) diff += labs((long)left[l0 + k] - (long)right[r0 + i + H + k]);
        if (best < 0 || diff < best) { best = diff; shift = i; }
    }
    return shift;
}

// 9. The correlator's sign and width: right minus left, whole pixels of the W-wide eye images; converted back with the
// separation and convergence the frame was drawn with it gives the model's invW to within a pixel's worth.
static void TestCorrelator()
{
    using namespace wiz3d::stereo;
    const int W = 1920;
    const int F = 512, S = F + 2 * ((int)(0.07f * W) + F / 16);   // AutoFocusVK's strip
    std::vector<int> row(W);
    unsigned seed = 12345;
    for (int x = 0; x < W; ++x) { seed = seed * 1103515245u + 12345u; row[x] = (int)((seed >> 16) & 255); }
    for (int D : { -120, -37, 0, 12, 90, 130 })
    {
        std::vector<int> right(W);
        for (int x = 0; x < W; ++x) right[x] = row[(x - D + W) % W];   // content D pixels to the right
        Check(CorrelatorShift(row, right, W, F, S) == D, "correlator shift is right-eye x minus left-eye x", "correlator",
              CorrelatorShift(row, right, W, F, S), D);
    }
    for (double s : { 0.05, 0.02 })
        for (double c : { 2.0, 10.0, 100.0 })
            for (double z : { 0.6 * c, c, 3.0 * c, 50.0 * c })
            {
                const double invW = 1.0 / z;
                // Where the model puts the point in each eye (right-only: left e = 0, right e = 2s), in pixels.
                const double xl = CrosshairPixelOffset(0.f, (float)c, (float)invW, (float)W);
                const double xr = CrosshairPixelOffset((float)(2.0 * s), (float)c, (float)invW, (float)W);
                const double d = xr - xl;
                CheckNear("right minus left is s * W * (1 - c * invW)", "correlator", d, s * W * (1.0 - c * invW), 1e-4);
                const int whole = (int)lround(d);
                const float back = InvWFromDisparity((float)whole, DisparityRightMinusLeft, (float)s, (float)c, (float)W);
                const double pixel = 1.0 / (s * W * c);   // the invW one pixel of disparity is worth
                Check(fabs(back - invW) <= 0.5 * pixel + 1e-6 || (back == 0.f && d > s * W), "disparity -> invW round trip",
                      "correlator", back, invW);
            }
}

// 10. The laser sight's per-eye offsets: the right eye's is the disparity a world point at the aim depth gets on the
// centre ray, the left's 0; the clamp is asymmetric and doubled for a one-eye mode.
static void TestCrosshair(const Proj& p)
{
    using namespace wiz3d::stereo;
    const double W = 1920.0;
    for (double s : { 0.05, 0.15 })
        for (double c : { 0.5, 10.0, 741.0 })
        {
            const Ubo u = StereoBuffer(s, c, true, p.p00, 1.0, 0.0);
            for (double d : kDepths)
            {
                double v[4], left[4], right[4];
                ViewPoint(p, d, 0.0, 0.0, v);
                MulPoint(v, p.P, left);
                memcpy(right, left, sizeof(left));
                ShaderShift(right, u);
                const double pxL = (left[0] / left[3] + 1.0) * 0.5 * W, pxR = (right[0] / right[3] + 1.0) * 0.5 * W;
                const float offL = CrosshairPixelOffset(0.f, (float)c, (float)(1.0 / d), (float)W);
                const float offR = CrosshairPixelOffset((float)u.sep, (float)c, (float)(1.0 / d), (float)W);
                CheckNear("left eye's sight on the centre", p.name, offL, 0.0, 0.0);
                CheckNear("right eye's sight at the world's disparity", p.name, offR, pxR - pxL, 2e-4);
                // Only a bad sample is clamped: 0.3 W in front, 0.1 W behind, for the moving eye.
                const float clamped = ClampedOverlayOffset((float)u.sep, (float)c, (float)(1.0 / d), (float)W, EyeRightOnly);
                const double lim = (c / d > 1.0 ? 0.30 : 0.10) * W;
                CheckNear("clamp", p.name, clamped, fmax(-lim, fmin(lim, (double)offR)), 1e-3);
            }
            // Before any sample the sight is on the screen plane: no offset in either eye.
            AimDepthState st;
            CheckNear("no sample: screen plane", p.name,
                      CrosshairPixelOffset((float)u.sep, (float)c, AimDepthInvW(st, (float)c), (float)W), 0.0, 1e-4);
        }
}

// 11. A settled depth assist writes nothing: with the loops inside their dead bands (a static scene's nearest and aim
// samples jittering 0.1%, frame times jittering 10%, samples on alternate frames), the convergence they publish, which
// StereoParamsUpdate renders with as it is, becomes bit-identical frame to frame, so StereoParamsFlush submits nothing.
// The 1/convergence smoothers approach their target geometrically and freeze once a step rounds to nothing.
static void TestSettledAssist()
{
    using namespace wiz3d::stereo;
    unsigned seed = 777;
    auto jitter = [&seed](float amp) { seed = seed * 1103515245u + 12345u; return 1.f + amp * ((float)((seed >> 8) & 0xFFFF) / 32768.f - 1.f); };
    for (int mode = 0; mode < 2; ++mode)
    {
        AutoConvergenceState ac;
        AutofocusState af;
        float last = 0.f;
        int changedAt = -1;
        for (int f = 0; f < 1200; ++f)
        {
            const float dt = (1.f / 60.f) * jitter(0.1f);
            const float sample = (f & 1) ? kNoDepthSample : 0.2867f * jitter(0.001f);
            const float c = mode == 0 ? UpdateAutoConvergence(ac, true, 0.05f, 10.f, 0.025f, 0.f, sample, dt)
                                      : UpdateAutofocus(af, true, 0.05f, 10.f, f == 0, f == 0 ? 0.1f : sample, 1.f, 0.f, dt);
            if (f && c != last) changedAt = f;
            last = c;
        }
        printf("  %s: published convergence last changed at frame %d of 1200\n", mode ? "autofocus" : "auto-convergence", changedAt);
        Check(changedAt > 0 && changedAt < 600, "a settled assist publishes a bit-identical convergence",
              mode ? "autofocus" : "auto-convergence", changedAt, 600);
    }
}

// 12. The laser sight under frame generation (LaserSightPlacement.h, as LaserSightDrawPair runs it): drawn after DLSS-G
// over the squeezed pair, each eye's sight lands where the half side-by-side composite puts the sight it draws into the
// full-size eye image (LaserSightDrawEyes at scale 2 x 1, then squeezed), to within the pixel the squeeze rounds; over
// the weave's input it lands where the weave without frame generation draws it. The pictures tile the region, the
// offset eye follows SwapEyes and stereo, and the centre never leaves its picture.
static void TestSightPair()
{
    using namespace wiz3d::stereo;
    using wiz3d::vk::SightRect;
    struct Size { int32_t W, H; SightRect region; };
    const Size sizes[] = { { 1920, 1080, { 0, 0, 1920, 1080 } }, { 2561, 1441, { 0, 0, 2561, 1441 } },
                           { 1920, 1200, { 0, 60, 1920, 1080 } }, { 3440, 1440, { 440, 0, 2560, 1440 } } };
    for (const Size& z : sizes)
    {
        const bool full = z.region.x == 0 && z.region.y == 0 && z.region.w == z.W && z.region.h == z.H;
        SightRect sq[2], wv[2];
        wiz3d::vk::SightPairPictures(z.region, z.W, true, sq);
        wiz3d::vk::SightPairPictures(z.region, z.W, false, wv);
        Check(sq[0].x == z.region.x && sq[0].x + sq[0].w == sq[1].x && sq[1].x + sq[1].w == z.region.x + z.region.w &&
              sq[0].w == z.region.w / 2, "squeezed halves tile the region as Compose splits it", "sight pair", sq[1].x, z.region.x + z.region.w / 2);
        Check(wv[0].x == z.region.x && wv[1].x == z.W + z.region.x && wv[1].w == z.region.w, "the weave's eyes one width apart",
              "sight pair", wv[1].x, z.W + z.region.x);
        for (double s : { 0.05, 0.15 })
            for (double c : { 0.5, 10.0, 741.0 })
                for (double dz : kDepths)
                {
                    const float e = (float)(2.0 * s), conv = (float)c, invW = (float)(1.0 / dz);
                    for (int swap = 0; swap < 2; ++swap)
                        for (int active = 0; active < 2; ++active)
                        {
                            int32_t cx[2], cy[2], wx[2], wy[2];
                            for (int i = 0; i < 2; ++i)
                            {
                                const bool right = wiz3d::vk::SightPictureIsRightEye(i, active != 0, swap != 0);
                                // Compose: the left eye on the left, the right on the right, swapped under SwapEyes;
                                // the left eye in both without stereo.
                                const bool wantRight = active ? (swap ? i == 0 : i == 1) : false;
                                Check(right == wantRight, "picture shows the eye Compose put there", "sight pair", right, wantRight);
                                wiz3d::vk::SightCentre(sq[i], right, active ? e : 0.f, conv, invW, &cx[i], &cy[i]);
                                wiz3d::vk::SightCentre(wv[i], right, active ? e : 0.f, conv, invW, &wx[i], &wy[i]);
                                Check(cx[i] >= sq[i].x && cx[i] < sq[i].x + sq[i].w && cy[i] == sq[i].y + sq[i].h / 2,
                                      "squeezed sight inside its half", "sight pair", cx[i], sq[i].x);
                                Check(wx[i] >= wv[i].x && wx[i] < wv[i].x + wv[i].w, "weave sight inside its eye", "sight pair", wx[i], wv[i].x);
                                // Without frame generation: the sight in the full-size eye image, at its centre plus that
                                // eye's offset, then the eye squeezed into its half (Half-SBS) or woven at full size.
                                const float off = right ? ClampedOverlayOffset(active ? e : 0.f, conv, invW, (float)z.W, EyeRightOnly) : 0.f;
                                const int32_t eyeX = z.W / 2 + (int32_t)lroundf(off);
                                if (full)
                                {
                                    const double outX = i * (z.W / 2) + eyeX * 0.5;
                                    Check(fabs(cx[i] - outX) <= 1.0, "squeezed sight where Half-SBS puts the eye's sight", "sight pair", cx[i], outX);
                                    Check(wx[i] == i * z.W + eyeX, "weave sight where the weave puts the eye's sight", "sight pair", wx[i], i * z.W + eyeX);
                                }
                            }
                            // The pair's disparity, in the eye's own pixels: the offset eye's minus the other's.
                            const float want = active ? ClampedOverlayOffset(e, conv, invW, (float)z.region.w, EyeRightOnly) : 0.f;
                            const int sign = swap ? -1 : 1;
                            const double sqDisp = (double)((cx[1] - sq[1].x) - (cx[0] - sq[0].x)) - (sq[1].w / 2 - sq[0].w / 2);
                            CheckNear("squeezed disparity is half the eye's", "sight pair", sqDisp * 2.0 * sign, want, 2.0);
                            const double wvDisp = (double)((wx[1] - wv[1].x) - (wx[0] - wv[0].x));
                            CheckNear("weave disparity is the eye's", "sight pair", wvDisp * sign, want, 1.0);
                        }
                }
    }
}

// 13. The near-plane floor the depth assist's loops take after a depth-buffer sample (AutoFocusVK.cpp): NearPlaneInvW of
// the map DepthSourcePresent composes (published row, viewport range) is 1 / near for standard, reversed finite,
// reversed infinite and flipped-Y projections under every viewport range, so the floor is twice the near plane,
// whatever the range; a map that cannot be built gives none.
static void TestNearPlaneFloor(const Proj& p, double n)
{
    using namespace wiz3d::stereo;
    float m22, m23;
    PublishedZRow(p, &m22, &m23);
    DepthMap ofDepth;
    DepthMapFromZRow(m22, m23, ofDepth);
    for (const ViewportRange& r : kRanges)
    {
        DepthMap map;
        Check(DepthMapWithDepthRange(ofDepth, (float)r.mn, (float)r.mx, map), "depth map with the viewport range", p.name, 0, 1);
        const float nearInvW = NearPlaneInvW(map, (float)r.mn, (float)r.mx);
        CheckNear("near plane through the composed map is 1/near", p.name, nearInvW, 1.0 / n, 1e-4 / n);
        CheckNear("floor is twice the near plane", p.name, ConvergenceFloorFromNearPlane(nearInvW), 2.0 * n, 1e-4 * n);
        // The near plane's own stored depth maps there: the floor is the projection's, not the range's.
        CheckNear("stored near-plane depth maps to it", p.name, DepthToInvW(map, StoredDepth(p, n, r.mn, r.mx)), 1.0 / n, 2e-3 / n);
    }
    const DepthMap none = { 0.f, 0.f };
    Check(ConvergenceFloorFromNearPlane(NearPlaneInvW(none, 0.f, 1.f)) == 0.f, "no map, no floor", p.name, 0, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// 14. The depth map measured from both eyes' depth rows with no projection (DepthCalibration.h, as DepthSourceVK.cpp
// runs it). The rows are rendered here, in double, from real projections: per pixel centre, the nearest segment of a
// row's scene (view-space x and w) under that eye's clip shift x += s * (w - c) (the left eye's s is 0), the far-plane
// rule of the vertex patch (clip z within 0.9999 of w shifts with no convergence term), stored through the viewport's
// depth range and rounded as the format stores it. Scenes hold angled walls, boxes and posts from 2 to 1000 units,
// sky between them, and on request draws the layer shifts otherwise: a HUD left unshifted and a first-person weapon at
// its own separation and convergence (VKViewModel).

namespace cal = wiz3d::vk::depthcal;

struct CalProj { const char* name; double m22, m23, n, f, minZ, maxZ; };   // depth after the divide = m22 + m23 / w

static CalProj CalStandard(double n, double f, double mn, double mx) { return { "standard", f / (f - n), -n * f / (f - n), n, f, mn, mx }; }
static CalProj CalReversed(double n, double f, double mn, double mx) { return { "reversed", -n / (f - n), n * f / (f - n), n, f, mn, mx }; }
static CalProj CalReversedInf(double n, double mn, double mx) { return { "reversed infinite", 0.0, n, n, 0.0, mn, mx }; }
// OpenGL's [-1, 1] depth taken to [0, 1] by the emulator's (z + w) / 2, then through the viewport.
static CalProj CalGL(double n, double f, double mn, double mx)
{
    return { "GL [-1,1] via (z+w)/2", 0.5 + 0.5 * (f + n) / (f - n), -f * n / (f - n), n, f, mn, mx };
}

enum CalFormat { CalD32 = 0, CalD24 = 1, CalD16 = 2 };
static const char* const kCalFormatName[] = { "D32F", "D24", "D16" };

static double CalQuantum(int fmt) { return fmt == CalD16 ? 1.0 / 65535.0 : (fmt == CalD24 ? 1.0 / 16777215.0 : 0.0); }

static float CalStore(double v, int fmt)
{
    if (fmt == CalD32) return (float)v;
    const double q = fmt == CalD16 ? 65535.0 : 16777215.0;
    return (float)(floor(v * q + 0.5) / q);
}

static double CalStored(const CalProj& p, double w) { return p.minZ + (p.m22 + p.m23 / w) * (p.maxZ - p.minZ); }

// A cleared buffer holds the far end of the range: the end where the projection's depth at infinity (m22) lies.
static double CalClear(const CalProj& p) { return fabs(p.m22 - 1.0) < fabs(p.m22) ? p.maxZ : p.minZ; }

struct CalSeg { double x0, w0, x1, w1; int pop; };   // pop: 0 world, 1 HUD (unshifted), 2 first-person weapon,
                                                     // 3 a second projection (three times the near plane: split screen)

struct CalCase
{
    CalProj p;
    int     fmt;
    double  sep, conv;         // e (the right eye's) and c, as the frame was drawn
    int     vpW;               // viewport width, pixels
    double  p00;
    double  vmSep, vmConv;     // the weapon's multipliers
};

static double CalRnd(uint32_t& s) { s = s * 1664525u + 1013904223u; return (double)(s >> 8) / 16777216.0; }

// One row's scene: objects at w log-uniform in [wMin, wMax] across the view and a little past its edges.
static void CalScene(uint32_t seed, double p00, double wMin, double wMax, bool extras, std::vector<CalSeg>& segs,
                     int objects = 28, double weaponFrom = 0.55, int huds = 2, bool weapon = true, double hudLen = 0.2)
{
    segs.clear();
    for (int k = 0; k < objects; ++k)
    {
        const double w = wMin * pow(wMax / wMin, CalRnd(seed));
        const double xc = (-1.15 + 2.3 * CalRnd(seed)) * w / p00;
        const double half = (0.02 + 0.08 * CalRnd(seed)) * w / p00;
        const double yaw = -1.2 + 2.4 * CalRnd(seed);
        const int shape = (int)(CalRnd(seed) * 3.0);
        const double cy = cos(yaw), sy = sin(yaw);
        if (shape == 0)
            segs.push_back({ xc - half * cy, w - half * sy, xc + half * cy, w + half * sy, 0 });
        else if (shape == 1)
        {
            // A box: its four faces, the nearest win.
            double cx[4], cw[4];
            const double sx[4] = { -1, 1, 1, -1 }, sw[4] = { -1, -1, 1, 1 };
            for (int i = 0; i < 4; ++i) { cx[i] = xc + half * (sx[i] * cy - sw[i] * sy); cw[i] = w + half * (sx[i] * sy + sw[i] * cy); }
            for (int i = 0; i < 4; ++i) segs.push_back({ cx[i], cw[i], cx[(i + 1) & 3], cw[(i + 1) & 3], 0 });
        }
        else segs.push_back({ xc - 0.15 * half, w, xc + 0.15 * half, w, 0 });   // a post facing the camera
    }
    if (extras)
    {
        // The weapon, right of centre and near; HUD bars drawn into the depth buffer, unshifted.
        if (weapon) segs.push_back({ weaponFrom * 0.9 / p00, 0.9, 0.95 * 1.3 / p00, 1.3, 2 });
        for (int h = 0; h < huds; ++h)
        {
            const double u0 = -0.95 + 1.9 * CalRnd(seed), len = 0.25 * hudLen + hudLen * CalRnd(seed);
            segs.push_back({ u0 * 0.3 / p00, 0.3, (u0 + len) * 0.3 / p00, 0.3, 1 });
        }
    }
}

// One eye's row: per pixel centre the nearest hit, stored as the format stores it; the clear value where none.
static void CalRenderRow(const std::vector<CalSeg>& segs, const CalCase& k, bool right, int step, int count, float* out)
{
    const double clear = CalClear(k.p);
    for (int i = 0; i < count; ++i)
    {
        const double u = (i * step + 0.5) / (0.5 * k.vpW) - 1.0;
        double best = 1e300;
        int bestPop = 0;
        bool splitScreen = false;
        for (const CalSeg& sg : segs) splitScreen |= sg.pop == 3;
        for (const CalSeg& sg : segs)
        {
            // Split screen: the second projection draws the view right of u = -0.15, the first the rest.
            if (sg.pop == 3 ? u < -0.15 : (u >= -0.15 && splitScreen)) continue;
            double s = 0.0, c = k.conv;
            if (right)
            {
                s = sg.pop == 1 ? 0.0 : (sg.pop == 2 ? k.sep * k.vmSep : k.sep);
                c = sg.pop == 2 ? k.conv * k.vmConv : k.conv;
            }
            for (int pass = 0; pass < 2; ++pass)
            {
                // p00 * x + s * (w - c) = u * w along the segment.
                const double dx = sg.x1 - sg.x0, dw = sg.w1 - sg.w0;
                const double den = k.p00 * dx + (s - u) * dw;
                if (fabs(den) < 1e-15) break;
                const double t = (u * sg.w0 - k.p00 * sg.x0 - s * sg.w0 + s * c) / den;
                if (t < 0.0 || t > 1.0) break;
                const double w = sg.w0 + t * dw;
                if (!(w > 0.0)) break;
                const double m23 = sg.pop == 3 ? 3.0 * k.p.m23 : k.p.m23;   // reversed infinite: the near plane tripled
                const double z01 = k.p.m22 + m23 / w;
                // The vertex patch's far-plane rule: clip z within 0.9999 of w is at infinity, no convergence term.
                if (pass == 0 && s != 0.0 && c != 0.0 && z01 >= 0.9999 && z01 * 0.9999 <= 1.0) { c = 0.0; continue; }
                if (z01 < 0.0 || z01 > 1.0) break;
                if (w < best) { best = w; bestPop = sg.pop; }
                break;
            }
        }
        const double stored = bestPop == 3 ? k.p.minZ + (k.p.m22 + 3.0 * k.p.m23 / best) * (k.p.maxZ - k.p.minZ) : CalStored(k.p, best);
        out[i] = CalStore(best < 1e300 ? stored : clear, k.fmt);
    }
}

enum CalScenes { CalSceneMixed, CalSceneNoExtras, CalSceneSky, CalSceneWall, CalScenePosts, CalSceneScreenPlane,
                 CalSceneWeaponHeavy, CalSceneHudHeavy, CalScenePostsOverWorld, CalSceneDenseHud, CalSceneSplitScreen, CalSceneWeaponOver, CalSceneOneDepth, CalSceneBigWeapon };

static cal::Scratch g_calScratch;
static double g_calMs = 0.0;
static int g_calFrames = 0;

// The rows of one calibration frame, as DepthSourceVK.cpp lays them out (8 rows, the viewport's span stepped to at most
// 2048 samples), and the estimate.
static void CalFrame(const CalCase& k, uint32_t seed, int scene, cal::FrameResult& res, const cal::Map* current = nullptr,
                     double wMin = 2.0, double wMax = 1000.0)
{
    const int step = (k.vpW + cal::kRowSamples - 1) / cal::kRowSamples, count = k.vpW / step;
    std::vector<float> L((size_t)cal::kRows * count), R((size_t)cal::kRows * count);
    std::vector<CalSeg> segs;
    for (int r = 0; r < cal::kRows; ++r)
    {
        const uint32_t s = seed * 7919u + 977u * (uint32_t)r;
        switch (scene)
        {
        // The weapon low on the screen: in the lower half of the rows.
        case CalSceneMixed:    CalScene(s, k.p00, wMin, wMax, true, segs, 28, 0.55, 2, r >= cal::kRows / 2); break;
        case CalSceneNoExtras: CalScene(s, k.p00, wMin, wMax, false, segs); break;
        // A sparse scene behind a weapon filling most of the view, or a busy HUD: the other population dominates.
        case CalSceneWeaponHeavy: CalScene(s, k.p00, wMin, wMax, true, segs, 4, -0.5, 0); break;
        case CalSceneHudHeavy:    CalScene(s, k.p00, wMin, wMax, true, segs, 4, 0.95, 12); break;
        // The ordinary scene under forty HUD bars at one depth; or with a weapon over most of the view.
        case CalSceneDenseHud:      CalScene(s, k.p00, wMin, wMax, true, segs, 28, 0.55, 40, false, 0.02); break;
        case CalSceneWeaponOver:    CalScene(s, k.p00, wMin, wMax, true, segs, 8, -0.5, 0); break;
        case CalSceneBigWeapon:     CalScene(s, k.p00, wMin, wMax, true, segs, 28, 0.2, 2, r >= cal::kRows / 2); break;
        case CalSceneOneDepth:
        {
            // Walls turned a little, every point between wMin and wMax: sloped (they match), all at about one depth.
            segs.clear();
            uint32_t q = s;
            for (int i = 0; i < 20; ++i)
            {
                const double w = 0.5 * (wMin + wMax), xc = (-1.1 + 2.2 * CalRnd(q)) * w / k.p00, hw = (0.03 + 0.05 * CalRnd(q)) * w / k.p00;
                const double dz = (CalRnd(q) - 0.5) * (wMax - wMin);
                segs.push_back({ xc - hw, w - dz, xc + hw, w + dz, 0 });
            }
            break;
        }
        case CalSceneSplitScreen:
        {
            // Two scenes side by side, the right one drawn with another projection.
            CalScene(s, k.p00, wMin, wMax, false, segs);
            std::vector<CalSeg> other;
            CalScene(s ^ 0x5555u, k.p00, wMin, wMax, false, other);
            for (CalSeg& sg : other) { sg.pop = 3; segs.push_back(sg); }
            break;
        }
        case CalSceneSky:      segs.clear(); break;
        case CalSceneWall:     segs.assign(1, CalSeg{ -100.0, 10.0, 100.0, 10.0, 0 }); break;
        case CalScenePosts:
            // A periodic depth pattern: a zigzag wall at 20 units (its slopes repeat every 0.08 of the view) with posts
            // at one depth in front of it, in front of the sky: every feature repeats within the search window.
            segs.clear();
            for (int i = -14; i <= 14; ++i)
            {
                const double x0 = 0.08 * i * 20.0 / k.p00, x1 = (0.08 * i + 0.04) * 20.0 / k.p00, x2 = (0.08 * i + 0.08) * 20.0 / k.p00;
                segs.push_back({ x0, 20.0, x1, 21.0, 0 });
                segs.push_back({ x1, 21.0, x2, 20.0, 0 });
                segs.push_back({ (0.08 * i + 0.02) * 12.0 / k.p00, 12.0, (0.08 * i + 0.03) * 12.0 / k.p00, 12.0, 0 });
            }
            break;
        case CalScenePostsOverWorld:
            // The same periodic posts in front of an ordinary scene: they are dropped, the scene still calibrates.
            CalScene(s, k.p00, wMin, wMax, true, segs, 28, 0.55, 2, r >= cal::kRows / 2);
            for (int i = -14; i <= 14; ++i) segs.push_back({ (0.08 * i + 0.02) * 1.5 / k.p00, 1.5, (0.08 * i + 0.03) * 1.5 / k.p00, 1.5, 0 });
            break;
        case CalSceneScreenPlane:
            // Everything at the screen plane: walls at w = c, flat or turned a little (sloped, so they match), the two
            // eyes' rows identical where they face the camera and nearly so elsewhere.
            segs.clear();
            for (int i = -3; i <= 3; ++i)
            {
                const double x = (0.27 * i + 0.013 * (r + 1)) * k.conv / k.p00, hw = 0.05 * k.conv / k.p00 * (1 + (i & 1));
                const double turn = (i & 1) ? 0.0 : 0.15 * hw * (i < 0 ? -1.0 : 1.0);
                segs.push_back({ x - hw, k.conv - turn, x + hw, k.conv + turn, 0 });
            }
            break;
        }
        CalRenderRow(segs, k, false, step, count, &L[(size_t)r * count]);
        CalRenderRow(segs, k, true, step, count, &R[(size_t)r * count]);
    }
    cal::Rows in;
    in.left = L.data();
    in.right = R.data();
    in.rows = cal::kRows;
    in.count = count;
    in.K = k.sep * k.vpW / (2.0 * step);
    in.convergence = k.conv;
    in.minDepth = (double)(float)k.p.minZ;
    in.maxDepth = (double)(float)k.p.maxZ;
    in.quantum = CalQuantum(k.fmt);
    // The weapon's multipliers, as the profile's VKViewModel gives them; none for a population the layer knows nothing of.
    in.vmSep = k.vmSep;
    in.vmConv = k.vmConv;
    const clock_t t0 = clock();
    cal::EstimateFrame(in, current, res, g_calScratch);
    g_calMs += 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;
    ++g_calFrames;
}

// The largest error of the map's invW over the scene's depths, as a fraction of the nearest depth's invW; the
// pinned fit is allowed its 1/far.
static double CalError(const cal::Map& m, const CalProj& p, double wLo, double wHi, double* worstW)
{
    double worst = 0.0;
    for (double w = wLo; w <= wHi * 1.0001; w *= 1.25)
    {
        const double got = m.a + m.b * CalStored(p, w);
        const double err = fabs(got - 1.0 / w) * wLo;
        if (err > worst) { worst = err; if (worstW) *worstW = w; }
    }
    return worst;
}

static void CalCheckAccepted(const CalCase& k, const cal::FrameResult& r, const char* what, double wLo, double wHi, double tol)
{
    char where[160];
    snprintf(where, sizeof where, "%s %s e=%.3g c=%.3g W=%d", k.p.name, kCalFormatName[k.fmt], k.sep, k.conv, k.vpW);
    Check(r.accepted, what, where, r.accepted, 1);
    if (!r.accepted) { printf("  (%s: %s, matches %d, votes %.1f, inliers %.1f, span %.1f, second %.2f)\n", where, r.why, r.matches, r.votes, r.inliers, r.span, r.second); return; }
    double ww = 0.0;
    const double finite = k.p.f > 0.0 && r.fit == cal::FitPinned ? 1.5 * wLo / k.p.f : 0.0;
    const double err = CalError(r.map, k.p, wLo, wHi, &ww);
    Check(err <= tol + finite, "calibrated invW within tolerance of 1/w over the scene", where, err, tol + finite);
    // Twice the near plane is the convergence floor: the map at the range's near end is 1 / near.
    CheckNear("calibrated near plane", where, 1.0 / r.nearInvW, k.p.n, 0.05);
}

static void TestCalibrationFrames()
{
    const double p11 = 1.0 / tan(0.5 * 1.0471975512), p00 = p11 * 9.0 / 16.0;
    // The owner's frame: e = 0.2, c = 3.57, 1920 wide, objects from 2 to 1000 units.
    const CalProj projs[] = {
        CalStandard(0.1, 10000.0, 0.0, 1.0),
        CalReversed(0.1, 10000.0, 0.0, 1.0),
        CalReversedInf(0.1, 0.0, 1.0),
        CalGL(0.1, 5000.0, 0.0, 1.0),
        CalStandard(0.1, 10000.0, 0.05, 0.95),
        CalReversedInf(0.05, 1.0, 0.0),            // an inverted viewport range
    };
    struct Sc { double sep, conv; int vpW; } setups[] = { { 0.2, 3.57, 1920 }, { 0.1, 10.0, 1920 }, { 0.05, 1.5, 1280 },
                                                          { 0.12, 6.0, 3840 }, { -0.1, 4.0, 1920 } };
    int accepted = 0, total = 0;
    for (const CalProj& p : projs)
        for (int fmt = 0; fmt < 3; ++fmt)
            for (const Sc& s : setups)
            {
                // D16 holds a near-to-far range of 1e5 badly: those cases are the D24/D32 ones; D16 gets a shallow one.
                CalCase k = { p, fmt, s.sep, s.conv, s.vpW, p00, 0.5, 0.3 };
                if (fmt == CalD16) k.p = p.f > 0.0 ? (p.m22 > 0.5 ? CalStandard(0.5, 600.0, p.minZ, p.maxZ) : CalReversed(0.5, 600.0, p.minZ, p.maxZ))
                                                   : CalReversedInf(0.5, p.minZ, p.maxZ);
                if (fmt == CalD16 && p.name[0] == 'G') k.p = CalGL(0.5, 600.0, p.minZ, p.maxZ);
                const double wHi = fmt == CalD16 ? 300.0 : 1000.0;
                for (uint32_t seed = 1; seed <= 3; ++seed)
                {
                    cal::FrameResult r;
                    CalFrame(k, seed, CalSceneMixed, r, nullptr, 2.0, wHi);
                    ++total;
                    accepted += r.accepted;
                    if (r.accepted)
                    {
                        double ww = 0.0;
                        const double finite = k.p.f > 0.0 && r.fit == cal::FitPinned ? 1.5 * 2.0 / k.p.f : 0.0;
                        const double err = CalError(r.map, k.p, 2.0, wHi, &ww);
                        char where[160];
                        snprintf(where, sizeof where, "%s %s e=%.3g c=%.3g W=%d seed %u", k.p.name, kCalFormatName[fmt], k.sep, k.conv, k.vpW, seed);
                        // Never a confident wrong map: whatever is accepted is right.
                        Check(err <= 0.01 + finite, "accepted map within 1% of the nearest invW over the scene", where, err, 0.01 + finite);
                        CheckNear("accepted map's near plane", where, 1.0 / r.nearInvW, k.p.n, 0.05);
                    }
                    else
                        printf("  not accepted: %s %s e=%.3g c=%.3g W=%d: %s (matches %d, votes %.1f, inliers %.1f, span %.1f, second %.2f)\n",
                               k.p.name, kCalFormatName[fmt], k.sep, k.conv, k.vpW, r.why, r.matches, r.votes, r.inliers, r.span, r.second);
                }
            }
    printf("  calibration frames: %d of %d accepted; estimator %.2f ms per frame\n", accepted, total, g_calMs / g_calFrames);
    Check(accepted >= total * 9 / 10, "most frames of real scenes are accepted", "calibration", accepted, total);

    // The owner's case, each projection, D32F: accepted and accurate.
    for (const CalProj& p : projs)
    {
        const CalCase k = { p, CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
        cal::FrameResult r;
        CalFrame(k, 11, CalSceneMixed, r);
        CalCheckAccepted(k, r, "owner's frame accepted", 2.0, 1000.0, 0.01);
        Check(r.fit == cal::FitPinned, "an infinite or distant far plane takes the pinned fit", p.name, r.fit, cal::FitPinned);
    }
    // Periodic posts in front of the scene: dropped as ambiguous, the scene still calibrates.
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        const CalCase k = { CalReversedInf(0.1, 0.0, 1.0), CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
        cal::FrameResult r;
        CalFrame(k, 60 + seed, CalScenePostsOverWorld, r);
        CalCheckAccepted(k, r, "scene behind periodic posts accepted", 2.0, 1000.0, 0.01);
        Check(r.ambiguous > 0, "the posts' repeated features are dropped", "posts over world", r.ambiguous, 1);
    }
    // A shallow finite projection (far 40 units): the pin's 1/far is too large to ignore, so the free fit is taken.
    {
        const CalCase k = { CalStandard(1.0, 40.0, 0.0, 1.0), CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
        cal::FrameResult r;
        CalFrame(k, 5, CalSceneMixed, r, nullptr, 2.0, 35.0);
        CalCheckAccepted(k, r, "shallow projection accepted", 2.0, 35.0, 0.01);
        Check(r.fit == cal::FitFree, "shallow projection takes the free fit", "far 40", r.fit, cal::FitFree);
    }

    // Not enough evidence: never a map.
    const CalCase base = { CalStandard(0.1, 10000.0, 0.0, 1.0), CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
    struct Neg { const char* what; double sep, conv; int scene; } negs[] = {
        { "zero separation", 0.0, 3.57, CalSceneMixed },
        { "tiny separation", 0.002, 3.57, CalSceneMixed },
        { "convergence not positive", 0.2, 0.0, CalSceneMixed },
        { "negative convergence", 0.2, -3.0, CalSceneMixed },
        { "all sky", 0.2, 3.57, CalSceneSky },
        { "one flat wall", 0.2, 3.57, CalSceneWall },
        { "a periodic depth pattern", 0.2, 3.57, CalScenePosts },
        { "everything at the screen plane", 0.2, 3.57, CalSceneScreenPlane },
    };
    for (const Neg& n : negs)
        for (int fmt = 0; fmt < 3; ++fmt)
        {
            CalCase k = base;
            k.fmt = fmt;
            k.sep = n.sep;
            k.conv = n.conv;
            for (uint32_t seed = 1; seed <= 2; ++seed)
            {
                cal::FrameResult r;
                CalFrame(k, seed, n.scene, r);
                Check(!r.accepted, "not enough evidence: no map", n.what, r.accepted, 0);
                if (seed == 1 && fmt == 0) printf("  %s: %s (unique matches %d, repeated %d, inliers %.1f)\n", n.what, r.why, r.matches, r.ambiguous, r.inliers);
            }
        }
}

// 14a. The matching itself (DepthCalibration.h RowVotes), on hand-made rows: a turned plane's stored depth is affine in
// x, so a slope's crossing is found to a fraction of a sample; a value found at two places in the search window casts
// no vote; a silhouette on the cleared depth is found to within a sample.
static void TestCalibrationMatching()
{
    const int n = 1024;
    const double shift = 37.25, K = 60.0;   // right minus left, samples; the window reaches -5 K to K
    auto ramp = [](double u) { return 0.5 + 0.0004 * u; };
    // One ramp on a cleared row, and two identical ramps 120 samples apart (the second within the window of most of
    // the first's features' crossings, and both within the second's).
    for (int twice = 0; twice < 2; ++twice)
    {
        std::vector<float> L(n, 1.f), R(n, 1.f);
        for (int x = 0; x < n; ++x)
            for (int rep = 0; rep <= twice; ++rep)
            {
                const double a = 300.0 + 120.0 * rep, len = twice ? 100.0 : 200.0;
                if (x >= a && x < a + len) L[x] = (float)ramp(x - a);
                const double xs = x - shift;
                if (xs >= a && xs < a + len) R[x] = (float)ramp(xs - a);
            }
        cal::Scratch s;
        int ambiguous = 0, slopes = 0, wrongSlope = 0, edges = 0, wrongEdge = 0;
        cal::detail::RowVotes(L.data(), R.data(), n, K, 0.0, s, ambiguous);
        for (const cal::Scratch::Vote& v : s.votes)
        {
            if (v.w == 1.0) { ++slopes; if (fabs(v.disp - shift) > 0.05) ++wrongSlope; }
            else { ++edges; if (fabs(v.disp - shift) > 1.0) ++wrongEdge; }
        }
        const char* where = twice ? "two identical ramps" : "one ramp";
        Check(slopes >= (twice ? 30 : 100), "slope features matched", where, slopes, twice ? 30 : 100);
        Check(wrongSlope == 0, "every slope vote at the shift, to 0.05 sample", where, wrongSlope, 0);
        Check(edges >= 2 && wrongEdge <= edges / 2, "silhouette votes at the shift (the background's anchor may be off)", where, wrongEdge, edges);
        Check(twice ? ambiguous > 20 : ambiguous == 0, "values found twice in the window cast no vote", where, ambiguous, twice ? 21 : 0);
    }
}

// 14c. What each guard is for, on frames built to need it: a dense HUD cluster outvotes nothing (the bins cap it), an
// unknown second population drawn through the same pin at comparable size makes the frame ambiguous, and a
// separation too small to resolve the scene's depth spread is no evidence.
static void TestCalibrationGuards()
{
    const CalCase base = { CalReversedInf(0.1, 0.0, 1.0), CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        cal::FrameResult r;
        CalFrame(base, 80 + seed, CalSceneDenseHud, r);
        CalCheckAccepted(base, r, "scene under a dense HUD accepted", 2.0, 1000.0, 0.01);
    }
    // Split screen: the right part of the view drawn with three times the near plane, a second line through the same
    // pin with about as much behind it. Neither may be taken for the scene.
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        CalCase k = base;
        k.vmSep = k.vmConv = 1.0;   // no weapon reading: the second line alone must tell
        cal::FrameResult r;
        CalFrame(k, 90 + seed, CalSceneSplitScreen, r);
        Check(!r.accepted, "two projections side by side: no map", "split screen", r.accepted, 0);
        if (seed == 1) printf("  split screen: %s (second %.2f)\n", r.accepted ? "accepted" : r.why, r.second);
    }
    // A weapon over a large part of the lower rows, at the scene's separation and 0.4 of its convergence (VKViewModel
    // Sep 1 Conv 0.4): a second line through the pin. Read as the weapon's, its matches support the scene's map.
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        CalCase k = base;
        k.vmSep = 1.0;
        k.vmConv = 0.4;
        cal::FrameResult r;
        CalFrame(k, 130 + seed, CalSceneBigWeapon, r);
        CalCheckAccepted(k, r, "a weapon through the pin, read as the weapon's", 2.0, 1000.0, 0.01);
    }
    // A weapon over most of the view, at the scene's separation and a tenth of its convergence (VKViewModel Sep 1
    // Conv 0.1): its line passes through the pin with disparities far behind the screen, and read as the scene it is
    // a map with a tenth of the near plane. The scene behind it is sparse, its matches a fifth or so of the weapon's
    // (with under a tenth, nothing in the rows tells the two apart: DepthCalibration.h, kWeaponReading).
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        CalCase k = base;
        k.vmSep = 1.0;
        k.vmConv = 0.1;
        cal::FrameResult r;
        CalFrame(k, 110 + seed, CalSceneWeaponOver, r);
        double ww = 0.0;
        const bool right = r.accepted && CalError(r.map, k.p, 2.0, 1000.0, &ww) <= 0.01;
        Check(!r.accepted || right, "the weapon read as the scene: no map, or the right one", r.why, r.accepted, 0);
        if (seed == 1) printf("  weapon at a tenth of the convergence over a sparse scene: %s (second %.2f)\n", r.accepted ? (right ? "accepted, right" : "accepted, WRONG") : r.why, r.second);
    }
    // Everything within 3% of one depth (11.8 to 12.2 units): a line through either end of the depth range explains it,
    // so neither the scale nor even the direction of depth is known. At e = 0.2 its few disparity bins hold too little;
    // at e = 0.02 the bins are a sample wide and it is the span that tells.
    for (int pk = 0; pk < 4; ++pk)
        for (uint32_t seed = 1; seed <= 2; ++seed)
        {
            CalCase k = base;
            k.p = (pk & 1) ? CalReversed(0.1, 1000.0, 0.0, 1.0) : CalStandard(0.1, 1000.0, 0.0, 1.0);
            k.sep = pk & 2 ? 0.02 : 0.2;
            cal::FrameResult r;
            CalFrame(k, 120 + seed, CalSceneOneDepth, r, nullptr, 11.8, 12.2);
            double ww = 0.0;
            const bool right = r.accepted && CalError(r.map, k.p, 2.0, 1000.0, &ww) <= 0.01 + 1.5 * 2.0 / 1000.0;
            Check(!r.accepted || right, "everything at one depth: no map, or the right one", k.p.name, r.accepted, 0);
            if (seed == 1) printf("  everything at one depth (%s, e=%.2f): %s (span %.1f samples)\n", k.p.name, k.sep, r.accepted ? (right ? "accepted, right" : "accepted, WRONG") : r.why, r.span);
        }
    // A separation of 0.0034 (K 3.3 samples, just measurable): the scene's disparities span too few samples to scale
    // the map.
    for (uint32_t seed = 1; seed <= 3; ++seed)
    {
        CalCase k = base;
        k.sep = 0.0034;
        cal::FrameResult r;
        CalFrame(k, 100 + seed, CalSceneMixed, r);
        double ww = 0.0;
        const bool right = r.accepted && CalError(r.map, k.p, 2.0, 1000.0, &ww) <= 0.01;
        Check(!r.accepted || right, "a tiny separation: no map, or the right one", r.why, r.accepted, 0);
        if (seed == 1) printf("  separation 0.0034: %s (span %.1f samples)\n", r.accepted ? "accepted" : r.why, r.span);
    }
}

// 14b. Never a confident wrong map: random projections, formats, separations, convergences, widths and weapon
// multipliers over scenes where the world dominates, where a weapon fills most of the view, and where a HUD does.
// Whatever is accepted must be right; most frames of ordinary scenes are accepted.
static void TestCalibrationStress()
{
    uint32_t seed = 4242;
    int accepted[4] = {}, total[4] = {}, wrong = 0;
    const int widths[] = { 1280, 1920, 2560, 3840 };
    for (int i = 0; i < 240; ++i)
    {
        const int pk = (int)(CalRnd(seed) * 5.0), fmt = (int)(CalRnd(seed) * 3.0), scene = i % 4;
        const double n = fmt == CalD16 ? 0.5 : 0.05 + 0.2 * CalRnd(seed), f = fmt == CalD16 ? 800.0 : 3000.0 + 20000.0 * CalRnd(seed);
        const bool inv = CalRnd(seed) < 0.2;
        const double mn = inv ? 1.0 : 0.0, mx = inv ? 0.0 : 1.0;
        CalProj p = pk == 0 ? CalStandard(n, f, mn, mx) : pk == 1 ? CalReversed(n, f, mn, mx) : pk == 2 ? CalReversedInf(n, mn, mx)
                  : pk == 3 ? CalGL(n, f, mn, mx) : CalStandard(n, f, 0.02, 0.98);
        CalCase k = { p, fmt, 0.03 + 0.27 * CalRnd(seed), 0.7 + 30.0 * CalRnd(seed) * CalRnd(seed), widths[(int)(CalRnd(seed) * 4.0)],
                      0.6 + 0.6 * CalRnd(seed), 0.1 + 0.6 * CalRnd(seed), 0.1 + 0.6 * CalRnd(seed) };
        if (CalRnd(seed) < 0.2) k.sep = -k.sep;
        const double wHi = fmt == CalD16 ? 300.0 : 1000.0;
        const int sc = scene == 0 ? CalSceneMixed : scene == 1 ? CalSceneWeaponHeavy : scene == 2 ? CalSceneHudHeavy : CalSceneNoExtras;
        cal::FrameResult r;
        CalFrame(k, 500 + i, sc, r, nullptr, 2.0, wHi);
        ++total[scene];
        if (!r.accepted) continue;
        ++accepted[scene];
        // Over the depths the search window reaches (nearer than c / (1 + kPopOut) nothing is matched; the map is
        // extrapolated there).
        const double lo = (std::max)(2.0, 1.05 * k.conv / (1.0 + cal::kPopOut));
        const double finite = k.p.f > 0.0 && r.fit == cal::FitPinned ? 1.5 * lo / k.p.f : 0.0;
        double ww = 0.0;
        const double err = CalError(r.map, k.p, lo, wHi, &ww);
        if (err > 0.01 + finite || fabs(1.0 / r.nearInvW - k.p.n) > 0.05 * k.p.n)
        {
            ++wrong;
            printf("  WRONG MAP: %s %s e=%.3g c=%.3g W=%d scene %d vm %.2f/%.2f: err %.4f at w %.3g, near %.4g (want %.4g), fit %s\n",
                   k.p.name, kCalFormatName[fmt], k.sep, k.conv, k.vpW, sc, k.vmSep, k.vmConv, err, ww, 1.0 / r.nearInvW, k.p.n, cal::FitName(r.fit));
        }
    }
    printf("  stress: accepted world %d/%d, weapon-heavy %d/%d, HUD-heavy %d/%d, no extras %d/%d; wrong maps %d\n",
           accepted[0], total[0], accepted[1], total[1], accepted[2], total[2], accepted[3], total[3], wrong);
    Check(wrong == 0, "no accepted map is wrong", "stress", wrong, 0);
    Check(accepted[0] >= total[0] * 8 / 10 && accepted[3] >= total[3] * 8 / 10, "ordinary scenes are mostly accepted", "stress",
          accepted[0] + accepted[3], total[0] + total[3]);
}

// 15. The tracker: a map only once three accepted frames agree (their median); a scene change (another near plane)
// drops it after three checks it fails and the fits that failed it start the next; frames with no evidence change
// nothing.
static void TestCalibrationTracker()
{
    const CalCase a = { CalReversedInf(0.1, 0.0, 1.0), CalD32, 0.2, 3.57, 1920, 1.0, 0.5, 0.3 };
    CalCase b = a;
    b.p = CalReversedInf(0.4, 0.0, 1.0);
    cal::Tracker t;
    int calibratedAt = -1;
    for (int f = 0; f < 5; ++f)
    {
        cal::FrameResult r;
        CalFrame(a, 100 + f, CalSceneMixed, r, t.calibrated ? &t.map : nullptr);
        const int ev = cal::TrackerUpdate(t, r);
        if ((ev & cal::TrackCalibrated) && calibratedAt < 0) calibratedAt = f;
    }
    Check(calibratedAt == 2, "calibrated at the third agreeing frame", "tracker", calibratedAt, 2);
    Check(t.calibrated && CalError(t.map, a.p, 2.0, 1000.0, nullptr) <= 0.01, "tracker map within 1%", "tracker",
          CalError(t.map, a.p, 2.0, 1000.0, nullptr), 0.01);
    // No evidence: nothing changes.
    const cal::Map before = t.map;
    for (int f = 0; f < 6; ++f)
    {
        cal::FrameResult r;
        CalFrame(a, 200 + f, f & 1 ? CalSceneSky : CalSceneWall, r, &t.map);
        cal::TrackerUpdate(t, r);
    }
    Check(t.calibrated && t.map.a == before.a && t.map.b == before.b, "frames without evidence keep the map", "tracker", t.calibrated, 1);
    // The near plane moves (a new scene): three misses, the map is dropped and re-learned from the fits that missed.
    int lostAt = -1, recalAt = -1;
    for (int f = 0; f < 6; ++f)
    {
        cal::FrameResult r;
        CalFrame(b, 300 + f, CalSceneMixed, r, t.calibrated ? &t.map : nullptr);
        const int ev = cal::TrackerUpdate(t, r);
        if ((ev & cal::TrackLost) && lostAt < 0) lostAt = f;
        if ((ev & cal::TrackCalibrated) && recalAt < 0) recalAt = f;
    }
    Check(lostAt == 2, "lost at the third miss", "tracker", lostAt, 2);
    Check(recalAt == 2, "re-learned from the three fits that missed", "tracker", recalAt, 2);
    Check(t.calibrated && CalError(t.map, b.p, 2.0, 1000.0, nullptr) <= 0.01, "new map within 1%", "tracker",
          CalError(t.map, b.p, 2.0, 1000.0, nullptr), 0.01);
    // Two agreeing fits and one from elsewhere are not three that agree.
    cal::Tracker u;
    cal::FrameResult r;
    CalFrame(a, 400, CalSceneMixed, r); cal::TrackerUpdate(u, r);
    CalFrame(b, 401, CalSceneMixed, r); cal::TrackerUpdate(u, r);
    CalFrame(a, 402, CalSceneMixed, r); cal::TrackerUpdate(u, r);
    Check(!u.calibrated, "two of three agreeing is not calibrated", "tracker", u.calibrated, 0);
    CalFrame(a, 403, CalSceneMixed, r); cal::TrackerUpdate(u, r);
    Check(u.calibrated && CalError(u.map, a.p, 2.0, 1000.0, nullptr) <= 0.01, "three of four agreeing: their median", "tracker",
          u.calibrated, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Frame starts (S3DWrapperVK\FrameStarts.h, StereoParams.cpp StereoParamsFlush): a game frame as its submits, each a
// list of depth events, replayed with a present (which makes a change of the values pending) after a submit that
// moves from frame to frame, the way a presenter thread lands it. The rule under test is FrameStarts::MayChange, with
// `scene` the image the layer's older rule takes for the scene's depth.
typedef std::vector<wiz3d::vk::DepthEvent> Submit;
typedef std::vector<Submit> GameFrame;

static wiz3d::vk::DepthEvent Clear(uint64_t image) { wiz3d::vk::DepthEvent e = { image, 0, true, 0, 0 }; return e; }
static wiz3d::vk::DepthEvent Draws(uint64_t image, uint32_t n) { wiz3d::vk::DepthEvent e = { image, n, false, 0, 0 }; return e; }

struct StartsRun { unsigned writes, splits, oldSplits, provenWrites, waitWrites; bool live; };

// proofOnly false: the scene rule alone (what the layer did before the proof existed), measured by the same tracker.
static StartsRun RunStarts(wiz3d::vk::FrameStarts& fs, const GameFrame& frame, int frames, uint64_t scene, bool proofOnly, uint32_t* present)
{
    StartsRun r = {};
    bool pending = true;
    for (int f = 0; f < frames; ++f)
    {
        const size_t presentAfter = (size_t)f % frame.size();
        for (size_t i = 0; i < frame.size(); ++i)
        {
            const Submit& ev = frame[i];
            const wiz3d::vk::FrameStarts::Decision dec = fs.Begin(ev, *present);
            bool clearsScene = false;
            for (const wiz3d::vk::DepthEvent& e : ev) clearsScene |= e.clear && e.image == scene;
            wiz3d::vk::FrameStarts::Rule rule = wiz3d::vk::FrameStarts::RuleScene;
            const bool allowed = proofOnly ? fs.MayChange(dec, *present, clearsScene, true, &rule) : clearsScene;
            const bool wrote = pending && allowed;
            if (wrote)
            {
                pending = false;
                ++r.writes;
                if (rule == wiz3d::vk::FrameStarts::RuleProven) ++r.provenWrites;
                if (rule == wiz3d::vk::FrameStarts::RuleWait) ++r.waitWrites;
            }
            fs.End(ev, wrote);
            r.live = dec.live;
            if (i == presentAfter) { ++*present; pending = true; }
        }
    }
    const wiz3d::vk::FrameStarts::Stats st = fs.TakeStats();
    r.splits = st.realSplits;
    r.oldSplits = st.oldSplits;
    return r;
}

static void TestFrameStarts()
{
    using wiz3d::vk::FrameStarts;
    const uint64_t X = 0x1000, Y = 0x2000, W = 0x3000;
    const int kWarm = 12, kRun = 240;
    struct Case { const char* name; GameFrame frame; uint64_t scene; bool sceneRuleSplits; bool proves; };
    const Case cases[] = {
        // A prepass and the pass that tests against it, split over submits.
        { "plain", { { Clear(X), Draws(X, 50) }, { Draws(X, 80) }, { Draws(X, 10) } }, X, false, true },
        // A second depth cleared between them, which holds more draws (the scene rule's pick).
        { "second depth between", { { Clear(X), Draws(X, 50) }, { Clear(Y), Draws(Y, 200) }, { Draws(X, 80) } }, Y, true, true },
        // Either may be the scene rule's pick over the presents: the rule under test must not care.
        { "second depth between, X the pick", { { Clear(X), Draws(X, 50) }, { Clear(Y), Draws(Y, 200) }, { Draws(X, 80) } }, X, false, true },
        // A depth the game never clears, drawn every frame: no start avoids splitting it, and it disproves none.
        { "never cleared", { { Clear(X), Draws(X, 50) }, { Draws(W, 5) }, { Draws(X, 80) } }, X, false, true },
        // The scene's depth cleared twice (a second layer over the scene): both clears are clean.
        { "cleared twice", { { Clear(X), Draws(X, 50) }, { Draws(X, 80) }, { Clear(X), Draws(X, 6) } }, X, false, true },
        // A clear ahead of nothing of its own, in the submit that ends the frame before: Y's start splits X.
        { "clear in the tail's submit", { { Draws(X, 30), Clear(Y), Draws(Y, 40) }, { Clear(X), Draws(X, 50) }, { Draws(X, 80) } }, Y, true, true },
        // The frame before's tail and the clear in one submit, nothing else cleared: nothing can be proven.
        { "tail and clear in one submit", { { Draws(X, 30), Clear(X), Draws(X, 50) }, { Draws(X, 80) } }, X, true, false },
        // The same with a second depth cleared after it: its start is that submit's, which splits X.
        { "tail, clear, second depth", { { Draws(X, 30), Clear(X), Draws(X, 50), Clear(Y), Draws(Y, 9) }, { Draws(X, 80) } }, X, true, false },
    };
    for (const Case& c : cases)
    {
        // The scene rule alone.
        {
            FrameStarts fs;
            uint32_t present = 0;
            RunStarts(fs, c.frame, kWarm, c.scene, false, &present);
            const StartsRun r = RunStarts(fs, c.frame, kRun, c.scene, false, &present);
            Check(r.writes > 0, "scene rule writes", c.name, r.writes, 1);
            Check((r.splits > 0) == c.sceneRuleSplits, "scene rule splits", c.name, r.splits, c.sceneRuleSplits ? 1 : 0);
        }
        // With the proof: from the first frame on where a start can be proven (the wait covers the frames it takes).
        {
            FrameStarts fs;
            uint32_t present = 0;
            const StartsRun w = RunStarts(fs, c.frame, kWarm + (int)FrameStarts::kProofWait, c.scene, true, &present);
            Check(w.waitWrites == 0, "no change while waiting for a proof", c.name, w.waitWrites, 0);
            if (c.proves) Check(w.splits == 0, "no depth buffer split from the first frame", c.name, w.splits, 0);
            const StartsRun r = RunStarts(fs, c.frame, kRun, c.scene, true, &present);
            Check(r.live == c.proves, "a start is proven", c.name, r.live, c.proves);
            if (c.proves)
            {
                Check(r.splits == 0, "no depth buffer split", c.name, r.splits, 0);
                Check(r.provenWrites == r.writes, "every change ahead of a proven start", c.name, r.provenWrites, r.writes);
                // A change is pending at every present and waits a frame at most twice over.
                Check(r.writes * 2 >= (unsigned)kRun, "changes keep going through", c.name, r.writes, kRun);
            }
            else Check(r.writes > 0, "falls back to the scene rule", c.name, r.writes, 1);
        }
    }
    // A proof gone stale: Q is cleared at the frame's start for a while (proven there), then in the frame's middle, the
    // way an emulator reuses a depth image in a new role. The present lands so that a change is pending at Q's clear.
    {
        const uint64_t Q = 0x4000;
        struct Move { const char* name; GameFrame before, after; unsigned allowed; };
        const Move moves[] = {
            // A small target beside the scene's depth: never a frame start, whatever its proof.
            { "small target moves", { { Clear(Q), Draws(Q, 2), Clear(X), Draws(X, 50) }, { Draws(X, 80) } },
                                    { { Clear(X), Draws(X, 50) }, { Clear(Q), Draws(Q, 2) }, { Draws(X, 80) } }, 0 },
            // A target as large as the scene's, cleared after draws on the scene's depth in its submit: seen at the submit.
            { "large target moves, scene drawn in its submit", { { Clear(Q), Draws(Q, 300), Clear(X), Draws(X, 250) }, { Draws(X, 80) } },
                                    { { Clear(X), Draws(X, 250) }, { Draws(X, 10), Clear(Q), Draws(Q, 300) }, { Draws(X, 80) } }, 0 },
            // The same in a submit of its own: nothing at that submit tells, so one change goes through before the
            // judgement of the cycle it began takes the proof away.
            { "large target moves, a submit of its own", { { Clear(Q), Draws(Q, 300), Clear(X), Draws(X, 250) }, { Draws(X, 80) } },
                                    { { Clear(X), Draws(X, 250) }, { Clear(Q), Draws(Q, 300) }, { Draws(X, 80) } }, 1 },
        };
        for (const Move& m : moves)
        {
            FrameStarts fs;
            uint32_t present = 0;
            const StartsRun a = RunStarts(fs, m.before, 60, X, true, &present);
            Check(a.splits == 0 && a.live, "proven before the move", m.name, a.splits, 0);
            const StartsRun b = RunStarts(fs, m.after, 240, X, true, &present);
            Check(b.splits <= m.allowed, "depth buffers split after the move", m.name, b.splits, m.allowed);
            Check(b.live && b.writes * 2 >= 240u, "changes keep going through after the move", m.name, b.writes, 240);
        }
    }
    // The frame's start in two submits (a small target, then the scene's depth): the change waits for the scene's.
    {
        const uint64_t P = 0x5000;
        const GameFrame frame = { { Clear(P), Draws(P, 40) }, { Clear(X), Draws(X, 400) }, { Draws(X, 300) } };
        FrameStarts fs;
        uint32_t present = 0;
        RunStarts(fs, frame, 60, X, true, &present);
        unsigned atSmall = 0, atScene = 0;
        bool pending = true;
        for (int f = 0; f < 120; ++f)
            for (size_t i = 0; i < frame.size(); ++i)
            {
                const FrameStarts::Decision dec = fs.Begin(frame[i], present);
                FrameStarts::Rule rule;
                const bool wrote = pending && fs.MayChange(dec, present, false, true, &rule);
                if (wrote) { pending = false; if (i == 0) ++atSmall; else if (i == 1) ++atScene; }
                fs.End(frame[i], wrote);
                if (i == (size_t)f % frame.size()) { ++present; pending = true; }
            }
        Check(atSmall == 0, "no change ahead of the small target's submit", "split start", atSmall, 0);
        Check(atScene >= 60, "changes ahead of the scene's clear", "split start", atScene, 60);
    }
    // Without a proof for kProofWaitAgain presents after one, the scene rule again.
    {
        FrameStarts fs;
        const GameFrame good = { { Clear(X), Draws(X, 50) }, { Draws(X, 80) } };
        uint32_t present = 0;
        RunStarts(fs, good, 40, X, true, &present);
        const Submit tail = { Draws(X, 30), Clear(X), Draws(X, 50) };
        FrameStarts::Rule rule = FrameStarts::RuleNone;
        uint32_t waited = 0;
        for (; waited < 2 * FrameStarts::kProofWaitAgain; ++waited)
        {
            const FrameStarts::Decision dec = fs.Begin(tail, present);
            fs.MayChange(dec, present, true, true, &rule);
            fs.End(tail, false);
            ++present;
            if (rule == FrameStarts::RuleScene) break;
        }
        Check(rule == FrameStarts::RuleScene && waited > FrameStarts::kProofWaitAgain - FrameStarts::kLivePresents,
              "the wait after a lost proof", "wait", waited, FrameStarts::kProofWaitAgain);
    }
    // A proven start is found in kCleanCycles + 1 of its own starts.
    {
        FrameStarts fs;
        const GameFrame frame = { { Clear(X), Draws(X, 50) }, { Draws(X, 80) } };
        uint32_t present = 0;
        for (unsigned f = 0; f <= FrameStarts::kCleanCycles; ++f)
        {
            const FrameStarts::Decision dec = fs.Begin(frame[0], present);
            Check(dec.proven == (f == FrameStarts::kCleanCycles), "proven at the fifth start", "proof", dec.proven, f == FrameStarts::kCleanCycles);
            fs.End(frame[0], false);
            fs.Begin(frame[1], present);
            fs.End(frame[1], false);
            ++present;
        }
        // It stays live while its clear is seen within kLivePresents presents, and is gone once the image is.
        const Submit other = { Draws(W, 3) };
        Check(fs.Begin(other, present + FrameStarts::kLivePresents - 1).live, "live within the window", "proof", 0, 1);
        fs.End(other, false);
        Check(!fs.Begin(other, present + FrameStarts::kLivePresents).live, "gone past the window", "proof", 1, 0);
        fs.End(other, false);
        Check(fs.Begin(frame[0], present).live, "live again at its clear", "proof", 0, 1);
        fs.End(frame[0], false);
        fs.Forget(X);
        Check(!fs.Begin(other, present).live, "forgotten with its image", "proof", 1, 0);
        fs.End(other, false);
    }
    // One split costs the proof, and kCleanCycles clean starts bring it back.
    {
        FrameStarts fs;
        const Submit start = { Clear(X), Draws(X, 50) }, rest = { Draws(X, 80) };
        const Submit dirty = { Clear(Y), Draws(Y, 4) };     // Y's start, with X's content from before it drawn on after
        uint32_t present = 0;
        auto frame = [&](bool withY)
        {
            const FrameStarts::Decision dec = fs.Begin(start, present);
            fs.End(start, false);
            if (withY) { fs.Begin(dirty, present); fs.End(dirty, false); }
            fs.Begin(rest, present);
            fs.End(rest, false);
            ++present;
            return dec;
        };
        for (int f = 0; f < 8; ++f) frame(true);
        Check(frame(true).proven, "X proven with Y between", "requalify", 0, 1);
        const Submit yStart = { Clear(Y), Draws(Y, 4) };
        Check(!fs.Begin(yStart, present).proven, "Y never proven", "requalify", 1, 0);
        fs.End(yStart, false);
    }
}

int main()
{
    // 16:9 at a 90 degree horizontal field of view, and a 60 degree vertical one.
    const double p11a = 1.0 / tan(0.5 * 1.0471975512), p00a = p11a * 9.0 / 16.0;
    const Proj projs[] = {
        PerspectiveLH(1.0, 16.0 / 9.0, 0.1, 1000.0),
        PerspectiveGL(p00a, p11a, 0.05, 5000.0),
        VulkanFlippedY(p00a, p11a, 0.1, 10000.0),
        ReversedInfiniteRH(p00a, p11a, 0.1),
        ReversedInfiniteLHJittered(1.0, 16.0 / 9.0, 0.01),
    };
    for (const Proj& p : projs)
    {
        TestShaderVsConstants(p);
        TestMatrixPatches(p);
        TestCameraOffset(p);
        TestReconstruction(p);
        TestStandIn(p);
        TestStereoMatrixInputs(p);
        TestCrosshair(p);
    }
    // Depth readback: the projections a Vulkan game's depth buffer holds (0..1 after the divide), near and far planes.
    struct DepthProj { Proj p; double n, f; };
    const DepthProj depthProjs[] = {
        { PerspectiveLH(1.0, 16.0 / 9.0, 0.1, 1000.0), 0.1, 1000.0 },
        { VulkanFlippedY(p00a, p11a, 0.1, 10000.0), 0.1, 10000.0 },
        { VulkanReversedFinite(p00a, p11a, 0.1, 10000.0), 0.1, 10000.0 },
        { ReversedInfiniteRH(p00a, p11a, 0.1), 0.1, 0.0 },
        { ReversedInfiniteLHJittered(1.0, 16.0 / 9.0, 0.01), 0.01, 0.0 },
    };
    for (const DepthProj& dp : depthProjs)
    {
        TestDepthMap(dp.p, dp.n, dp.f);
        for (const ViewportRange& r : kRanges) TestReduction(dp.p, dp.n, dp.f, r);
        TestNearPlaneFloor(dp.p, dp.n);
    }
    TestAimUnderCrop();
    TestCorrelator();
    TestSettledAssist();
    TestSightPair();
    TestCalibrationMatching();
    TestCalibrationFrames();
    TestCalibrationGuards();
    TestCalibrationStress();
    TestCalibrationTracker();
    TestFrameStarts();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

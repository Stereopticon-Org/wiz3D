/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of the DX9 stereo paths in S3DWrapper9: CBaseStereoRenderer::UpdateProjectionMatrix, CalculateMatrix,
// CalculateFPMatrix and the per-draw constants in BaseStereoRenderer-inl.h (ModifyVSMatricesWVP, ModifyVSMatricesP,
// SetModifiedShaderConstants, the fixed-function branch of SetViewStages), with GetShaderConvergenceDelta. Each step is
// written out again here in double, except Dx9AB, which the wrapper calls from Shared/StereoControls.h and which is
// called here the same way (in float, with the same arguments). TestsPack\StereoControlsTest proves Dx9AB itself.
// Parts (e) to (i) prove the depth-assist side (S3DWrapper9/DepthGrid9.h, which the wrapper and this test share, and
// its use in BaseStereoRenderer_DepthAssist.cpp): the depth map of each driver projection against points projected
// through the stereo paths above, the GPU reduction restated texel by texel, the correlator's conversion, and the laser
// sight's placement per eye; (e2) which depth map each kind of shader draw may vote for, and (j) the depth values the
// StretchRect emulation for depth stand-ins writes.
// Build and run: TestsPack\Dx9StereoPathTest\run.bat

#include <stdio.h>
#include <math.h>
#include <string.h>
#include <vector>

#include "../../Shared/StereoControls.h"
#include "../../Shared/AutoConvergence.h"
#include "../../S3DWrapper9/DepthGrid9.h"

using namespace wiz3d::stereo;
using namespace wiz3d::stereo::dx9;

static int g_failures = 0;
static int g_checks   = 0;

static void CheckClose(const char* what, double got, double want, double scale, double tol = 2e-5)
{
    ++g_checks;
    if (fabs(got - want) <= tol * (fabs(scale) + 1e-30)) return;
    ++g_failures;
    printf("  FAIL  %s: got %.9g, want %.9g (scale %.3g)\n", what, got, want, scale);
}

static void CheckTrue(const char* what, bool ok)
{
    ++g_checks;
    if (ok) return;
    ++g_failures;
    printf("  FAIL  %s\n", what);
}

// Row-vector D3D style: m[r*4+c] is _(r+1)(c+1).
static void Mul(const double* a, const double* b, double* out)
{
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
        {
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) acc += a[r * 4 + k] * b[k * 4 + c];
            out[r * 4 + c] = acc;
        }
}

static void MulPoint(const double* p, const double* m, double* out)
{
    for (int c = 0; c < 4; ++c)
    {
        double acc = 0.0;
        for (int r = 0; r < 4; ++r) acc += p[r] * m[r * 4 + c];
        out[c] = acc;
    }
}

static bool Invert(const double* m, double* out)
{
    double a[4][8];
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c) a[r][c] = m[r * 4 + c];
        for (int c = 0; c < 4; ++c) a[r][4 + c] = (r == c) ? 1.0 : 0.0;
    }
    for (int col = 0; col < 4; ++col)
    {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-300) return false;
        if (piv != col) for (int c = 0; c < 8; ++c) { double t = a[col][c]; a[col][c] = a[piv][c]; a[piv][c] = t; }
        const double d = a[col][col];
        for (int c = 0; c < 8; ++c) a[col][c] /= d;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col) continue;
            const double f = a[r][col];
            if (f == 0.0) continue;
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[r * 4 + c] = a[r][4 + c];
    return true;
}

static void Transpose(const double* m, double* out)
{
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[c * 4 + r] = m[r * 4 + c];
}

static void PerspectiveLH(double xScale, double yScale, double zn, double zf, double* m)
{
    memset(m, 0, 16 * sizeof(double));
    m[0]  = xScale;
    m[5]  = yScale;
    m[10] = zf / (zf - zn);
    m[11] = 1.0;
    m[14] = -zn * zf / (zf - zn);
}

static void PerspectiveRH(double xScale, double yScale, double zn, double zf, double* m)
{
    memset(m, 0, 16 * sizeof(double));
    m[0]  = xScale;
    m[5]  = yScale;
    m[10] = zf / (zn - zf);
    m[11] = -1.0;
    m[14] = zn * zf / (zn - zf);
}

// UpdateProjectionMatrix's synthetic driver projection ("Our Projection matrix"), with GlobalData.h's DEFAULT_FOV,
// DEFAULT_ZNEAR and DEFAULT_ZFAR.
static const double kDefaultFov   = 3.14159265358979323846 / (3.0 + 1.0 / 3.0);
static const double kDefaultZNear = 1.0;
static const double kDefaultZFar  = 1e7;
static const double kMaxConvergence = 1e6;   // GlobalData.h MAX_CONVERGENCE

static void SyntheticProjection(double aspect, double* m)
{
    const double yScale = 1.0 / tan(kDefaultFov / 2.0);
    const double m33 = kDefaultZFar / (kDefaultZFar - kDefaultZNear);
    memset(m, 0, 16 * sizeof(double));
    m[0]  = yScale / aspect;
    m[5]  = yScale;
    m[10] = m33;
    m[11] = 1.0;
    m[14] = -kDefaultZNear * m33;
}

// ---------------------------------------------------------------------------------------------------------------
// The wrapper's steps.

// AddStereoTerms (BaseStereoRenderer_InternalClasses.h): A * row 1 to row 3, B * row 1 to row 4.
static void AddStereoTerms(double* m, double A, double B)
{
    for (int c = 0; c < 4; ++c)
    {
        m[8 + c]  += A * m[c];
        m[12 + c] += B * m[c];
    }
}

// StereoTerms (BaseStereoRenderer_Main.cpp): Dx9AB at C and at a unit convergence.
static void StereoTerms(float e, float C, const double* P, double& A, double& B, double& dBdC)
{
    if ((float)P[0] == 0.f) { A = B = dBdC = 0.0; return; }
    float a, b, unitA, slope;
    Dx9AB(e, C, (float)P[0], (float)P[11], a, b);
    Dx9AB(e, 1.f, (float)P[0], (float)P[11], unitA, slope);
    A = a; B = b; dBdC = slope;
}

struct Camera
{
    double e;
    double A, B, dBdC;
    double FPA, FPB, FPdBdC;
    double projection[16];          // ProjectionMatrix
    double T31, T41, dT31, dT41;    // TransformBeforeViewport._31/_41 and their slopes in C
};

// UpdateProjectionMatrix's per-eye loop: CalculateMatrix, then CalculateFPMatrix when the game projection is
// perspective.
static void BuildCamera(float e, float C, const double* DP, const double* gameFP, Camera& cam)
{
    cam.e = e;
    StereoTerms(e, C, DP, cam.A, cam.B, cam.dBdC);
    // CalculateMatrix
    double SP[16], inv[16], T[16];
    memcpy(SP, DP, sizeof SP);
    AddStereoTerms(SP, cam.A, cam.B);
    Invert(DP, inv);
    Mul(inv, SP, T);
    cam.T31 = T[8];
    cam.T41 = T[12];
    double term[16] = { 0 }, slope[16];
    for (int c = 0; c < 4; ++c) term[12 + c] = cam.dBdC * DP[c];
    Mul(inv, term, slope);
    cam.dT31 = slope[8];
    cam.dT41 = slope[12];
    // CalculateFPMatrix
    if (gameFP)
    {
        StereoTerms(e, C, gameFP, cam.FPA, cam.FPB, cam.FPdBdC);
        memcpy(cam.projection, gameFP, sizeof cam.projection);
        AddStereoTerms(cam.projection, cam.FPA, cam.FPB);
    }
}

// GetShaderConvergenceDelta.
static double ShaderConvergenceDelta(float C, float shift)
{
    if (shift == 0.f || C == 0.f) return 0.0;
    const float inverse = 1.0f / C + shift;
    float shifted;
    if (inverse * C > 0.0f && fabsf(inverse) * (float)kMaxConvergence > 1.0f)
        shifted = 1.0f / inverse;
    else
        shifted = C < 0.0f ? -(float)kMaxConvergence : (float)kMaxConvergence;
    return (double)(shifted - C);
}

// SetViewStages, fixed-function branch.
static void FixedFunctionMatrix(const Camera& cam, double mult, double dC, double* out)
{
    memcpy(out, cam.projection, 16 * sizeof(double));
    if (mult == 1.0 && dC == 0.0) return;
    AddStereoTerms(out, (mult - 1.0) * cam.FPA, mult * (cam.FPB + dC * cam.FPdBdC) - cam.FPB);
}

// SetModifiedShaderConstants (methods 0 and 1) and ModifyVSMatricesWVP: {1, 0, m31, m41}.
static void Dp4Constants(const Camera& cam, double mult, double dC, double& m31, double& m41)
{
    m31 = mult * (cam.T31 + dC * cam.dT31);
    m41 = mult * (cam.T41 + dC * cam.dT41);
}

// ModifyVSMatricesP on one non-transposed or transposed projection constant.
static void ProjectionConstant(const Camera& cam, double mult, float C, double dC, const double* M, bool transposed,
                               double* out)
{
    const float e = (float)(mult * cam.e);
    const float Cdraw = (float)(C + dC);
    float m31 = 0.f, m41 = 0.f;
    if ((float)M[0] != 0.f)
        Dx9AB(e, Cdraw, (float)M[0], (float)(transposed ? M[14] : M[11]), m31, m41);
    memcpy(out, M, 16 * sizeof(double));
    if (transposed)
        for (int r = 0; r < 4; ++r)
        {
            out[r * 4 + 2] += m31 * M[r * 4 + 0];
            out[r * 4 + 3] += m41 * M[r * 4 + 0];
        }
    else
        AddStereoTerms(out, m31, m41);
}

// SetModifiedShaderConstants, method 2: {e * multiplier, C, 0, zNear}, read by x += c.x * (w - c.y).
static void Method2Constants(const Camera& cam, double mult, float C, double dC, double* c)
{
    c[0] = (float)(cam.e * mult);
    c[1] = (float)(C + dC);
}

// ---------------------------------------------------------------------------------------------------------------

struct NamedProjection { const char* name; double m[16]; };

static int GameProjections(NamedProjection* out)
{
    out[0].name = "LH";            PerspectiveLH(1.3032, 1.7321, 0.2, 1280.0, out[0].m);
    out[1].name = "RH";            PerspectiveRH(0.9, 1.6, 0.5, 800.0, out[1].m);
    out[2].name = "LH mirrored";   PerspectiveLH(-1.0, 1.7778, 0.1, 5000.0, out[2].m);
    out[3].name = "RH mirrored";   PerspectiveRH(-1.4, 1.9, 1.0, 100.0, out[3].m);
    out[4].name = "LH narrow";     PerspectiveLH(2.4, 3.2, 3.0, 20000.0, out[4].m);
    return 5;
}

// A view-space point at depth d in front of a camera of either handedness (w = d).
static void ViewPoint(const double* P, double d, double* v)
{
    v[0] = 0.4 * d + 1.5;
    v[1] = -0.2 * d;
    v[2] = (P[11] > 0.0 ? 1.0 : -1.0) * d;
    v[3] = 1.0;
}

static const float  kSeps[]   = { 0.01f, 0.05f, -0.05f, 0.15f };
static const float  kConvs[]  = { 0.5f, 10.f, 250.f, -25.f };
static const double kDepths[] = { 0.6, 4.0, 10.0, 90.0, 700.0 };

// (a) The game supplies the fixed-function projection and it is the driver projection: the fixed-function draw gets
// x += e * (w - C) and nothing else; the dp4 constants agree.
static void TestFixedFunctionGameProjection()
{
    printf("(a) fixed function, driver projection is the game's\n");
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    for (int p = 0; p < n; ++p) for (float s : kSeps) for (float C : kConvs) for (int mode = 0; mode < 3; ++mode)
    {
        const double* P = projs[p].m;
        float e[2];
        EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
        for (int eye = 0; eye < 2; ++eye)
        {
            Camera cam;
            BuildCamera(e[eye], C, P, P, cam);
            double FP[16];
            FixedFunctionMatrix(cam, 1.0, 0.0, FP);
            double m31, m41;
            Dp4Constants(cam, 1.0, 0.0, m31, m41);
            for (double d : kDepths)
            {
                double v[4], mono[4], stereo[4];
                ViewPoint(P, d, v);
                MulPoint(v, P, mono);
                MulPoint(v, FP, stereo);
                const double want = ForwardShift(e[eye], C, (float)d);
                const double scale = fabs(e[eye]) * (d + fabs(C)) + 1e-6;
                CheckClose("FP: x += e * (w - C)", stereo[0] - mono[0], want, scale);
                CheckClose("FP: y unchanged", stereo[1], mono[1], fabs(mono[1]) + 1.0, 1e-12);
                CheckClose("FP: z unchanged", stereo[2], mono[2], fabs(mono[2]) + 1.0, 1e-12);
                CheckClose("FP: w unchanged", stereo[3], mono[3], d, 1e-12);
                CheckClose("dp4: x += e * (w - C)", m31 * mono[2] + m41 * mono[3], want, scale, 1e-4);
            }
        }
    }
    // The sign of e per eye: symmetric left negative, right positive; right only and left only shift one eye.
    float eL, eR;
    EyeSeparations(0.05f, EyeSymmetric, eL, eR);
    CheckTrue("symmetric: e_left = -s, e_right = +s", eL == -0.05f && eR == 0.05f);
    EyeSeparations(0.05f, EyeRightOnly, eL, eR);
    CheckTrue("right only: e_left = 0, e_right = +2s", eL == 0.f && eR == 0.1f);
    EyeSeparations(0.05f, EyeLeftOnly, eL, eR);
    CheckTrue("left only: e_left = -2s, e_right = 0", eL == -0.1f && eR == 0.f);
}

// (b) The driver projection is the synthetic one (AlwaysUseDefaultProjectionMatrixForVS) while the game's
// fixed-function projection is a different one: the fixed-function draw still gets x += e * (w - C) in the game's clip
// space, and the shaders get the shader-only form. Reusing the driver projection's A and B for the fixed-function
// matrix, as the wrapper once did, does not; the test must see that.
static void TestFixedFunctionSyntheticDriver()
{
    printf("(b) fixed function, driver projection is the synthetic one\n");
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    const double aspects[] = { 4.0 / 3.0, 16.0 / 9.0, 32.0 / 9.0 };
    int reuseDiffers = 0, reuseCases = 0;
    for (double aspect : aspects) for (int p = 0; p < n; ++p) for (float s : kSeps) for (float C : kConvs)
        for (int mode = 0; mode < 3; ++mode)
        {
            double DP[16];
            SyntheticProjection(aspect, DP);
            const double* P = projs[p].m;
            float e[2];
            EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
            for (int eye = 0; eye < 2; ++eye)
            {
                Camera cam;
                BuildCamera(e[eye], C, DP, P, cam);
                double FP[16];
                FixedFunctionMatrix(cam, 1.0, 0.0, FP);
                double m31, m41;
                Dp4Constants(cam, 1.0, 0.0, m31, m41);
                CheckClose("dp4 z constant is e * C / Q", m31, e[eye] * C / DP[10], fabs(e[eye]) * fabs(C) + 1e-6, 1e-4);
                CheckClose("dp4 w constant is e * (1 - C)", m41, e[eye] * (1.0 - C), fabs(e[eye]) * (1.0 + fabs(C)) + 1e-6, 1e-4);
                double reuse[16];
                memcpy(reuse, P, sizeof reuse);
                AddStereoTerms(reuse, cam.A, cam.B);
                for (double d : kDepths)
                {
                    double v[4], mono[4], stereo[4], wrong[4];
                    ViewPoint(P, d, v);
                    MulPoint(v, P, mono);
                    MulPoint(v, FP, stereo);
                    MulPoint(v, reuse, wrong);
                    const double want = ForwardShift(e[eye], C, (float)d);
                    const double scale = fabs(e[eye]) * (d + fabs(C)) + 1e-6;
                    CheckClose("FP: x += e * (w - C)", stereo[0] - mono[0], want, scale);
                    CheckClose("FP: w unchanged", stereo[3], mono[3], d, 1e-12);
                    if (e[eye] != 0.f)
                    {
                        ++reuseCases;
                        if (fabs((wrong[0] - mono[0]) - want) > 1e-3 * scale) ++reuseDiffers;
                    }
                }
            }
        }
    CheckTrue("the driver projection's A and B on the game's matrix are caught as wrong", reuseDiffers > reuseCases / 2);
}

// (c) A per-shader convergence shift: the draw converges at 1 / (1/C + shift) with its separation unchanged, on every
// path and with each driver projection: the game's (also standing for the cached VS projection) and the synthetic one.
static void TestShaderConvergenceShift()
{
    printf("(c) per-shader convergence shift\n");
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    const float  shifts[] = { 0.05f, -0.02f, 0.4f, -0.0015f };
    const double mults[]  = { 1.0, 0.5, -1.0, 2.0 };
    const float  convs[]  = { 0.5f, 10.f, 250.f, -25.f };
    for (int p = 0; p < n + 1; ++p) for (float s : kSeps) for (float C : convs) for (float shift : shifts)
        for (double mult : mults) for (int mode = 0; mode < 3; ++mode)
        {
            const bool synthetic = p == n;
            double DP[16];
            if (synthetic) SyntheticProjection(16.0 / 9.0, DP);
            else memcpy(DP, projs[p].m, sizeof DP);
            const double* P = synthetic ? projs[0].m : projs[p].m;   // the game's projection

            const double dC = ShaderConvergenceDelta(C, shift);
            const double inverse = 1.0 / C + shift;
            if (!(inverse * C > 0.0) || fabs(inverse) * kMaxConvergence <= 1.0) continue;   // tested below
            const double Cshader = 1.0 / inverse;
            CheckClose("the delta lands on 1 / (1/C + shift)", C + dC, Cshader, fabs(Cshader), 1e-5);

            float e[2];
            EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
            for (int eye = 0; eye < 2; ++eye)
            {
                Camera cam;
                BuildCamera(e[eye], C, DP, P, cam);
                const double eDraw = mult * e[eye];
                double m31, m41;
                Dp4Constants(cam, mult, dC, m31, m41);
                double FP[16], PC[16], PCt[16], Pt[16];
                FixedFunctionMatrix(cam, mult, dC, FP);
                ProjectionConstant(cam, mult, C, dC, P, false, PC);
                Transpose(P, Pt);
                ProjectionConstant(cam, mult, C, dC, Pt, true, PCt);
                double PCtBack[16];
                Transpose(PCt, PCtBack);
                if (synthetic)
                {
                    const double Q = DP[10];
                    CheckClose("dp4 synthetic: z constant at the shader's C", m31, eDraw * Cshader / Q,
                               fabs(eDraw) * fabs(Cshader) + 1e-6, 1e-4);
                    CheckClose("dp4 synthetic: w constant at the shader's C", m41, eDraw * (1.0 - Cshader),
                               fabs(eDraw) * (1.0 + fabs(Cshader)) + 1e-6, 1e-4);
                }
                for (double d : kDepths)
                {
                    double v[4], mono[4], stereo[4];
                    ViewPoint(P, d, v);
                    MulPoint(v, P, mono);
                    const double want = eDraw * (d - Cshader);
                    const double scale = fabs(eDraw) * (d + fabs(Cshader)) + 1e-6;
                    if (!synthetic)
                        CheckClose("dp4 game DP: x += m * e * (w - C')", m31 * mono[2] + m41 * mono[3], want, scale, 1e-4);
                    else
                    {
                        // Shader-only: e * (1 - C' * (1 - depth / Q)) after the divide.
                        const double ndc = (m31 * mono[2] + m41 * mono[3]) / mono[3];
                        const double depth = mono[2] / mono[3];
                        CheckClose("dp4 synthetic: shader-only form at C'", ndc,
                                   eDraw * (1.0 - Cshader * (1.0 - depth / DP[10])),
                                   fabs(eDraw) * (1.0 + fabs(Cshader)) + 1e-6, 1e-4);
                    }
                    MulPoint(v, FP, stereo);
                    CheckClose("FP: x += m * e * (w - C')", stereo[0] - mono[0], want, scale, 1e-4);
                    MulPoint(v, PC, stereo);
                    CheckClose("projection constant: x += m * e * (w - C')", stereo[0] - mono[0], want, scale, 1e-4);
                    MulPoint(v, PCtBack, stereo);
                    CheckClose("transposed projection constant: same", stereo[0] - mono[0], want, scale, 1e-4);
                }
                // Separation unchanged: at infinity the shift per w is m * e whatever the shift.
                const double far = 1e9;
                double v[4], mono[4], stereo[4];
                ViewPoint(P, far, v);
                MulPoint(v, P, mono);
                MulPoint(v, FP, stereo);
                CheckClose("FP: separation at infinity is m * e", (stereo[0] - mono[0]) / mono[3], eDraw,
                           fabs(eDraw) + 1e-6, 1e-4);
            }
        }

    // A shift that takes 1/C + shift to zero or past it puts the plane at MAX_CONVERGENCE with C's sign; zero shift and
    // zero C change nothing; nothing divides by zero.
    CheckClose("1/C + shift == 0: plane at +MAX", 10.f + ShaderConvergenceDelta(10.f, -0.1f), kMaxConvergence, kMaxConvergence, 1e-6);
    CheckClose("1/C + shift < 0: plane at +MAX", 10.f + ShaderConvergenceDelta(10.f, -0.5f), kMaxConvergence, kMaxConvergence, 1e-6);
    CheckClose("negative C flipped: plane at -MAX", -25.f + ShaderConvergenceDelta(-25.f, 0.5f), -kMaxConvergence, kMaxConvergence, 1e-6);
    CheckTrue("zero shift: no delta", ShaderConvergenceDelta(10.f, 0.f) == 0.0);
    CheckTrue("zero C: no delta", ShaderConvergenceDelta(0.f, 0.3f) == 0.0);
    CheckTrue("finite at the edge", isfinite(ShaderConvergenceDelta(1e-3f, -1000.f)));
}

// (d) Patch method 2: constants {e * multiplier, C, 0, zNear} with no squaring; the emitted x += c.x * (w - c.y) is the
// forward model at the draw's convergence.
static void TestMethod2()
{
    printf("(d) patch method 2\n");
    const double mults[] = { 1.0, 0.5, -1.0 };
    const float  shifts[] = { 0.f, 0.05f };
    for (float s : kSeps) for (float C : kConvs) for (double mult : mults) for (float shift : shifts)
        for (int mode = 0; mode < 3; ++mode)
        {
            float e[2];
            EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
            const double dC = ShaderConvergenceDelta(C, shift);
            for (int eye = 0; eye < 2; ++eye)
            {
                double DP[16];
                SyntheticProjection(16.0 / 9.0, DP);
                Camera cam;
                BuildCamera(e[eye], C, DP, nullptr, cam);
                double c[2];
                Method2Constants(cam, mult, C, dC, c);
                CheckClose("c.x is e * multiplier", c[0], mult * e[eye], fabs(e[eye]) + 1e-9, 1e-6);
                CheckClose("c.y is the draw's convergence", c[1], C + dC, fabs(C + dC), 1e-6);
                for (double w : kDepths)
                    CheckClose("x += c.x * (w - c.y)", c[0] * (w - c[1]), mult * e[eye] * (w - (C + dC)),
                               fabs(e[eye]) * (w + fabs(C + dC)) + 1e-9, 1e-5);
                if (mode == EyeSymmetric && s > 0.f && mult > 0.0)
                    CheckTrue("symmetric: left shifts left, right shifts right at infinity",
                              eye == 0 ? c[0] < 0.0 : c[0] > 0.0);
            }
        }
}

// ---------------------------------------------------------------------------------------------------------------
// Depth assist.

static void ToFloat(const double* m, float* f)
{
    for (int i = 0; i < 16; ++i) f[i] = (float)m[i];
}

// What the depth buffer holds for a clip-space point under a viewport depth range, in float as the GPU reads it.
static float StoredDepth(const double* clip, float minZ, float maxZ)
{
    const double depth = clip[2] / clip[3];
    return (float)(minZ + depth * (maxZ - minZ));
}

static const float kRanges[][2] = { { 0.f, 1.f }, { 0.1f, 0.9f }, { 0.f, 0.25f }, { 0.5f, 1.f } };

// (e) The depth map of each kind of driver projection returns the right inverse distance, LH and RH, mirrored, under
// viewport ranges other than 0..1, and the shift the stereo paths above apply to a point is NdcShift at that invW:
// for the game's projection directly, and for the synthetic one with points projected through arbitrary game
// projections (no knowledge of them in the map).
static void TestDepthMaps()
{
    printf("(e) depth maps\n");
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    for (int p = 0; p < n; ++p) for (const auto& range : kRanges)
    {
        const double* P = projs[p].m;
        float Pf[16];
        ToFloat(P, Pf);
        float m22 = 0.f, m23 = 0.f;
        CheckTrue("game projection: z row found", GameDepthRow(Pf, m22, m23));
        DepthMap map;
        CheckTrue("game projection: map built", GameDepthMap(m22, m23, range[0], range[1], map));
        const double zn = -P[14] / P[10], zf = -P[14] / (P[10] - P[11]);   // _43 / _33 and the far plane, either hand
        for (double d : kDepths)
        {
            if (d < fabs(zn) || d > fabs(zf)) continue;
            double v[4], clip[4];
            ViewPoint(P, d, v);
            MulPoint(v, P, clip);
            const float invW = DepthToInvW(map, StoredDepth(clip, range[0], range[1]));
            // A 24-bit-ish depth read: the map's slope times float rounding of the stored value bounds the error.
            const double tolInvW = 8.0 * 1.2e-7 * (fabs(map.a) + fabs(map.b)) + 1e-5 / d;
            CheckClose("game map: invW = 1 / w", invW, 1.0 / d, 1.0, tolInvW);
            for (float s : kSeps) for (float C : kConvs)
            {
                float e[2];
                EyeSeparations(s, EyeSymmetric, e[0], e[1]);
                Camera cam;
                BuildCamera(e[1], C, P, P, cam);
                double FP[16], stereo[4];
                FixedFunctionMatrix(cam, 1.0, 0.0, FP);
                MulPoint(v, FP, stereo);
                const double ndc = (stereo[0] - clip[0]) / clip[3];
                const double allow = fabs(e[1]) * (fabs(C) * tolInvW + 1e-5 * (1.0 + fabs(C) / d)) + 1e-9;
                CheckClose("game map: the applied shift is NdcShift(e, C, invW)", NdcShift(e[1], C, invW), ndc, allow, 1.0);
            }
        }
    }

    const double aspects[] = { 4.0 / 3.0, 16.0 / 9.0 };
    for (double aspect : aspects) for (int p = 0; p < n; ++p) for (const auto& range : kRanges)
    {
        double DP[16];
        SyntheticProjection(aspect, DP);
        const double* P = projs[p].m;
        DepthMap map;
        CheckTrue("synthetic: map built", SyntheticDepthMap((float)DP[10], range[0], range[1], map));
        for (double d : kDepths) for (float s : kSeps) for (float C : kConvs) for (int mode = 0; mode < 3; ++mode)
        {
            double v[4], clip[4];
            ViewPoint(P, d, v);
            MulPoint(v, P, clip);
            if (clip[2] < 0.0 || clip[2] > clip[3]) continue;   // outside the game's depth range
            const float invW = DepthToInvW(map, StoredDepth(clip, range[0], range[1]));
            float e[2];
            EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
            for (int eye = 0; eye < 2; ++eye)
            {
                Camera cam;
                BuildCamera(e[eye], C, DP, P, cam);
                double m31, m41;
                Dp4Constants(cam, 1.0, 0.0, m31, m41);
                const double ndc = (m31 * clip[2] + m41 * clip[3]) / clip[3];
                const double scale = fabs(e[eye]) * (1.0 + fabs(C)) + 1e-6;
                CheckClose("synthetic map: the dp4 shift is NdcShift(e, C, invW)", NdcShift(e[eye], C, invW), ndc, scale, 1e-4);
                CheckClose("synthetic map: and Dx9ShaderOnlyNdcShift", NdcShift(e[eye], C, invW),
                           Dx9ShaderOnlyNdcShift(e[eye], C, (float)(clip[2] / clip[3]), (float)DP[10]), scale, 1e-4);
            }
        }
    }

    // What has no straight-line map is refused: orthographic, an oblique near plane, a w that is not view z.
    float ortho[16] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 0.01f, 0,  0, 0, 0.5f, 1 };
    float m22, m23;
    CheckTrue("orthographic: no z row", !GameDepthRow(ortho, m22, m23));
    float oblique[16];
    ToFloat(projs[0].m, oblique);
    oblique[2] = 0.3f;
    CheckTrue("oblique near plane: no z row", !GameDepthRow(oblique, m22, m23));
    float wFromX[16];
    ToFloat(projs[0].m, wFromX);
    wFromX[3] = 0.2f;
    CheckTrue("w depends on x: no z row", !GameDepthRow(wFromX, m22, m23));
    DepthMap map;
    CheckTrue("an empty viewport depth range: no map", !SyntheticDepthMap(1.f, 0.5f, 0.5f, map));
}

// (e3) The convergence floor UpdateDepthAssist gives both loops after a depth sample: ConvergenceFloorFromNearPlane of
// NearPlaneInvW of the snapshot's map (composed with its viewport range) at that range. kConvergenceNearPlaneFloor
// near planes in the map's unit: 2 on the synthetic map, whose invW counts the game's near plane, for any synthetic
// projection and range; 2 * zn in clip w on the game-projection map, LH and RH, mirrored, under any range. A sample
// without a map (the correlator's) has none, and the loops honour it.
static void TestConvergenceFloor()
{
    printf("(e3) convergence floor from the depth map's near plane\n");
    const double aspects[] = { 4.0 / 3.0, 16.0 / 9.0 };
    for (double aspect : aspects) for (const auto& range : kRanges)
    {
        double DP[16];
        SyntheticProjection(aspect, DP);
        DepthMap map;
        CheckTrue("floor: synthetic map built", SyntheticDepthMap((float)DP[10], range[0], range[1], map));
        CheckClose("floor: the synthetic map's near plane is 1", NearPlaneInvW(map, range[0], range[1]), 1.0, 1.0, 1e-6);
        CheckClose("floor: synthetic, 2 near planes",
                   ConvergenceFloorFromNearPlane(NearPlaneInvW(map, range[0], range[1])), 2.0, 2.0, 1e-6);
    }
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    for (int p = 0; p < n; ++p) for (const auto& range : kRanges)
    {
        const double* P = projs[p].m;
        float Pf[16];
        ToFloat(P, Pf);
        float m22 = 0.f, m23 = 0.f;
        DepthMap map;
        CheckTrue("floor: game map built", GameDepthRow(Pf, m22, m23) && GameDepthMap(m22, m23, range[0], range[1], map));
        const double zn = fabs(-P[14] / P[10]);
        CheckClose("floor: the game map's near plane is 1 / zn", NearPlaneInvW(map, range[0], range[1]), 1.0 / zn,
                   1.0 / zn, 1e-4);
        const float floorC = ConvergenceFloorFromNearPlane(NearPlaneInvW(map, range[0], range[1]));
        CheckClose("floor: game projection, 2 zn", floorC, 2.0 * zn, 2.0 * zn, 1e-4);
        // The nearest thing at the near plane with no budget: auto-convergence's target, zn, would be inside the floor.
        AutoConvergenceState st;
        UpdateAutoConvergence(st, true, 0.05f, (float)(1000.0 * zn), 0.f, floorC, (float)(1.0 / zn), 1.f / 60.f);
        CheckClose("floor: auto-convergence's target stops at it", st.target, floorC, floorC, 1e-6);
    }
    const DepthMap none = { 0.f, 0.f };
    CheckClose("floor: none without a map", ConvergenceFloorFromNearPlane(NearPlaneInvW(none, 0.f, 1.f)), 0.0, 1.0, 0.0);
}

// (e2) Which depth map a vertex-shader draw votes for (ShaderDrawDepthKind, used by CountDepthPassDraw): the map's invW
// must be in the unit of w in the x += e * (w - C) the draw was given. Patch method 2 applies it on the shader's own
// clip w, and ModifyVSMatricesP on the clip w of the shader's own projection constant, so under the synthetic driver
// projection the synthetic map (near-plane multiples) is wrong for them by the game's near plane: method 2 then has no
// map (the correlator measures it), method 2 under the game's driver projection and the projection-only path read the
// game-projection map of the right z row, and the shift they apply is NdcShift at that invW.
static void TestShaderDrawUnits()
{
    printf("(e2) shader draws: the depth map in the unit of their shift\n");
    NamedProjection projs[8];
    const int n = GameProjections(projs);
    double DP[16];
    SyntheticProjection(16.0 / 9.0, DP);
    float DPf[16];
    ToFloat(DP, DPf);
    int syntheticWrong = 0, syntheticCases = 0;
    for (int p = 0; p < n; ++p)
    {
        const double* P = projs[p].m;
        float Pf[16], Ptf[16];
        ToFloat(P, Pf);
        double Pt[16];
        Transpose(P, Pt);
        ToFloat(Pt, Ptf);
        float gm22 = 0.f, gm23 = 0.f;
        CheckTrue("game projection: z row", GameDepthRow(Pf, gm22, gm23));

        // The kinds.
        float m22 = 0.f, m23 = 0.f;
        CheckTrue("driver path, synthetic driver: synthetic map",
                  ShaderDrawDepthKind(ShaderPathDriverProjection, true, false, 0.f, 0.f, nullptr, false, m22, m23) == DepthMapSynthetic);
        CheckTrue("driver path, game driver: game map",
                  ShaderDrawDepthKind(ShaderPathDriverProjection, false, true, gm22, gm23, nullptr, false, m22, m23) == DepthMapGame &&
                  m22 == gm22 && m23 == gm23);
        CheckTrue("method 2, synthetic driver: no map",
                  ShaderDrawDepthKind(ShaderPathOwnClipW, true, false, 0.f, 0.f, nullptr, false, m22, m23) == DepthMapNone);
        CheckTrue("method 2, game driver: game map with the driver's row",
                  ShaderDrawDepthKind(ShaderPathOwnClipW, false, true, gm22, gm23, nullptr, false, m22, m23) == DepthMapGame &&
                  m22 == gm22 && m23 == gm23);
        CheckTrue("projection-only, no matrix: no map",
                  ShaderDrawDepthKind(ShaderPathOwnProjection, true, false, 0.f, 0.f, nullptr, false, m22, m23) == DepthMapNone);
        float pm22 = 0.f, pm23 = 0.f, ptm22 = 0.f, ptm23 = 0.f;
        CheckTrue("projection-only: game map with the shader matrix's own row, synthetic driver or not",
                  ShaderDrawDepthKind(ShaderPathOwnProjection, true, false, 0.f, 0.f, Pf, false, pm22, pm23) == DepthMapGame &&
                  pm22 == gm22 && pm23 == gm23);
        CheckTrue("projection-only, transposed constant: the same row",
                  ShaderDrawDepthKind(ShaderPathOwnProjection, false, true, 0.f, 0.f, Ptf, true, ptm22, ptm23) == DepthMapGame &&
                  ptm22 == gm22 && ptm23 == gm23);
        // The projection-only path ignores the driver's row: the shader's own matrix decides.
        float dm22 = 0.f, dm23 = 0.f;
        GameDepthRow(DPf, dm22, dm23);
        CheckTrue("projection-only: not the driver's row",
                  ShaderDrawDepthKind(ShaderPathOwnProjection, false, true, dm22, dm23, Pf, false, m22, m23) == DepthMapGame &&
                  m22 == gm22 && m23 == gm23);

        DepthMap gameMap, synthMap;
        CheckTrue("game map built", GameDepthMap(gm22, gm23, 0.f, 1.f, gameMap));
        CheckTrue("synthetic map built", SyntheticDepthMap((float)DP[10], 0.f, 1.f, synthMap));
        const double zn = fabs(-P[14] / P[10]), zf = fabs(-P[14] / (P[10] - P[11]));
        for (double d : kDepths)
        {
            if (d < zn || d > zf) continue;
            double v[4], clip[4];
            ViewPoint(P, d, v);
            MulPoint(v, P, clip);
            const float stored = StoredDepth(clip, 0.f, 1.f);
            const float invWGame = DepthToInvW(gameMap, stored);
            const float invWSynth = DepthToInvW(synthMap, stored);
            const double tolInvW = 8.0 * 1.2e-7 * (fabs(gameMap.a) + fabs(gameMap.b)) + 1e-5 / d;
            for (float s : kSeps) for (float C : kConvs)
            {
                float e[2];
                EyeSeparations(s, EyeSymmetric, e[0], e[1]);
                Camera cam;
                BuildCamera(e[1], C, DP, nullptr, cam);
                const double allow = fabs(e[1]) * (fabs(C) * tolInvW + 1e-5 * (1.0 + fabs(C) / d)) + 1e-9;
                // Method 2: x += c.x * (w - c.y) on the shader's clip w.
                double c[2];
                Method2Constants(cam, 1.0, C, 0.0, c);
                const double method2Ndc = c[0] * (clip[3] - c[1]) / clip[3];
                CheckClose("method 2: the shift is NdcShift at the game map's invW", NdcShift(e[1], C, invWGame), method2Ndc,
                           allow, 1.0);
                // The projection-only path: the shader's projection constant with its own terms.
                double PC[16], stereo[4];
                ProjectionConstant(cam, 1.0, C, 0.0, P, false, PC);
                MulPoint(v, PC, stereo);
                CheckClose("projection-only: the shift is NdcShift at its own row's invW", NdcShift(e[1], C, invWGame),
                           (stereo[0] - clip[0]) / clip[3], allow, 1.0);
                // What the synthetic map would have given them: wrong unless the near plane is 1.
                if (e[1] != 0.f && C != 0.f)
                {
                    ++syntheticCases;
                    if (fabs(NdcShift(e[1], C, invWSynth) - method2Ndc) > 1e-3 * fabs(e[1]) * (1.0 + fabs(C) / d))
                        ++syntheticWrong;
                }
            }
        }
    }
    CheckTrue("the synthetic map's samples are caught as wrong for these draws", syntheticWrong > syntheticCases / 2);

    float ortho[16] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 0.01f, 0,  0, 0, 0.5f, 1 };
    float m22, m23;
    CheckTrue("projection-only, orthographic constant: no map",
              ShaderDrawDepthKind(ShaderPathOwnProjection, true, false, 0.f, 0.f, ortho, false, m22, m23) == DepthMapNone);
}

// (j) The StretchRect emulation's depth write: what depthCopy (INTZ, DF24, DF16) and depthCopyRAWZ write as oDepth
// stores, through D3D's round-to-nearest float to UNORM conversion, the bits the source held, for every 24-bit and
// 16-bit value; the RAWZ bytes are read back as UNORM8. A plain float constant 1 / (2^24 - 1) would not: checked.
static void TestDepthCopyValues()
{
    printf("(j) depth copy values\n");
    const double max24 = 16777215.0, max16 = 65535.0;
    int intzFails = 0, df16Fails = 0, rawzFails = 0, naiveFails = 0;
    for (unsigned n = 0; n <= 16777215u; ++n)
    {
        // INTZ and DF24 return the stored depth in .r: n / (2^24 - 1) as a float.
        const float sampled = (float)(n / max24);
        if ((unsigned)floor((double)sampled * max24 + 0.5) != n) ++intzFails;
        // RAWZ: the bytes as UNORM8.
        const float a = (float)((n >> 16) / 255.0), r = (float)(((n >> 8) & 0xff) / 255.0), g = (float)((n & 0xff) / 255.0);
        const float rawz = RawzStoredDepth(a, r, g);
        if ((unsigned)floor((double)rawz * max24 + 0.5) != n) ++rawzFails;
        const float naive = (float)n * (1.f / 16777215.f);
        if ((unsigned)floor((double)naive * max24 + 0.5) != n) ++naiveFails;
    }
    for (unsigned n = 0; n <= 65535u; ++n)
    {
        const float sampled = (float)(n / max16);
        if ((unsigned)floor((double)sampled * max16 + 0.5) != n) ++df16Fails;
    }
    CheckTrue("INTZ / DF24: every 24-bit value written back unchanged", intzFails == 0);
    CheckTrue("DF16: every 16-bit value written back unchanged", df16Fails == 0);
    CheckTrue("RAWZ: every 24-bit value written back unchanged", rawzFails == 0);
    CheckTrue("RAWZ with a plain 1 / (2^24 - 1) constant would not be", naiveFails > 0);
    if (intzFails || df16Fails || rawzFails)
        printf("    fails: INTZ %d, DF16 %d, RAWZ %d (naive %d)\n", intzFails, df16Fails, rawzFails, naiveFails);
    CheckTrue("RAWZ: 0 is 0", RawzStoredDepth(0.f, 0.f, 0.f) == 0.f);
    CheckTrue("RAWZ: all ones is 1", RawzStoredDepth(1.f, 1.f, 1.f) == 1.f);
}

// The GPU side of one reduction pass, restated: the quad's attributes interpolated to each pixel centre, point sampling
// (texel floor(u * texW), clamp addressing), the maximum of the 16 taps; the first pass maps stored depth to a + b * d.
static void SimulatePass(const std::vector<float>& src, int texW, int texH, float x0, float y0, float w, float h,
                         int outW, int outH, bool first, float a, float b, std::vector<float>& out)
{
    float coords[4][kDepthGridTaps][2];
    DepthGridPassCoords(x0, y0, w, h, (float)texW, (float)texH, outW, outH, coords);
    out.assign((size_t)outW * outH, 0.f);
    for (int oy = 0; oy < outH; ++oy)
        for (int ox = 0; ox < outW; ++ox)
        {
            const float tx = (ox + 0.5f) / outW, ty = (oy + 0.5f) / outH;
            float m = -3.4e38f;
            for (int tap = 0; tap < kDepthGridTaps; ++tap)
            {
                float uv[2];
                for (int c = 0; c < 2; ++c)
                {
                    const float top = coords[0][tap][c] + tx * (coords[1][tap][c] - coords[0][tap][c]);
                    const float bot = coords[2][tap][c] + tx * (coords[3][tap][c] - coords[2][tap][c]);
                    uv[c] = top + ty * (bot - top);
                }
                int sx = (int)floorf(uv[0] * texW), sy = (int)floorf(uv[1] * texH);
                sx = sx < 0 ? 0 : (sx > texW - 1 ? texW - 1 : sx);
                sy = sy < 0 ? 0 : (sy > texH - 1 ? texH - 1 : sy);
                const float t = src[(size_t)sy * texW + sx];
                const float vt = first ? t * b : t;
                if (vt > m) m = vt;
            }
            out[(size_t)oy * outW + ox] = first ? m + a : m;
        }
}

// The whole reduction of the eye in the top eyeH rows of a texW x texH depth texture.
static bool SimulateReduction(const std::vector<float>& depth, int texW, int texH, int eyeW, int eyeH, float a, float b,
                              std::vector<float>& grid)
{
    DepthGridLevel levels[kDepthGridMaxLevels];
    const int n = PlanDepthGridLevels(eyeW, eyeH, levels, kDepthGridMaxLevels);
    if (n == 0) return false;
    std::vector<float> cur;
    SimulatePass(depth, texW, texH, 0.f, 0.f, (float)eyeW, (float)eyeH, levels[0].width, levels[0].height, true, a, b, cur);
    for (int k = 1; k < n; ++k)
    {
        std::vector<float> next;
        SimulatePass(cur, levels[k - 1].width, levels[k - 1].height, 0.f, 0.f, (float)levels[k - 1].width,
                     (float)levels[k - 1].height, levels[k].width, levels[k].height, false, 0.f, 0.f, next);
        cur.swap(next);
    }
    grid.swap(cur);
    return levels[n - 1].width == kDepthGridWidth && levels[n - 1].height == kDepthGridHeight;
}

static unsigned g_rng = 12345u;
static float Rand01()
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return (g_rng >> 8) * (1.f / 16777216.f);
}

// (f) The reduction: the plan's steps stay within 4 texels per axis and end on the grid; restated on depth images
// (random scenes with one-texel near objects), every cell holds at least the maximum invW of the texels centred in it
// (nothing thin is missed, at any resolution) and at most the maximum over that footprint grown by one source texel
// (the only straddling is the first pass's); in the wide target the right eye below the left one never leaks in.
static void TestReduction()
{
    printf("(f) depth reduction\n");
    struct Size { int w, h; bool wide; };
    const Size sizes[] = { { 1920, 1080, false }, { 1366, 768, false }, { 3840, 2160, false }, { 800, 600, false },
                           { 2560, 1080, false }, { 640, 480, false }, { 100, 60, false }, { 1920, 1080, true },
                           { 1280, 720, true }, { 1680, 1050, true } };
    for (const Size& sz : sizes)
    {
        DepthGridLevel levels[kDepthGridMaxLevels];
        const int nLevels = PlanDepthGridLevels(sz.w, sz.h, levels, kDepthGridMaxLevels);
        CheckTrue("plan: ends on the grid", nLevels > 0 && levels[nLevels - 1].width == kDepthGridWidth &&
                                            levels[nLevels - 1].height == kDepthGridHeight);
        int pw = sz.w, ph = sz.h;
        for (int k = 0; k < nLevels; ++k)
        {
            CheckTrue("plan: each step at most 4 texels per axis",
                      pw <= kDepthGridTapsPerAxis * levels[k].width && ph <= kDepthGridTapsPerAxis * levels[k].height);
            pw = levels[k].width; ph = levels[k].height;
        }

        const int texW = sz.w, texH = sz.wide ? 2 * sz.h : sz.h;
        std::vector<float> depth((size_t)texW * texH);
        // A reversed-Z-like map (b > 0) and a standard one (b < 0), both through the same code.
        for (int variant = 0; variant < 2; ++variant)
        {
            const float b = variant == 0 ? -1.f : 1.f;
            const float a = variant == 0 ? 1.f : 0.f;
            for (int y = 0; y < texH; ++y)
                for (int x = 0; x < texW; ++x)
                {
                    float t = 0.5f + 0.4f * Rand01();                          // scenery
                    if (y >= sz.h) t = variant == 0 ? 0.f : 1.f;               // the right eye: invW 1, nearer than all
                    depth[(size_t)y * texW + x] = t;
                }
            // Thin near objects in the left eye: single texels and one-texel lines.
            for (int k = 0; k < 40; ++k)
            {
                const int x = (int)(Rand01() * sz.w) % sz.w, y = (int)(Rand01() * sz.h) % sz.h;
                depth[(size_t)y * texW + x] = variant == 0 ? 0.05f : 0.95f;
            }
            const int lineX = sz.w / 3;
            for (int y = 0; y < sz.h; ++y) depth[(size_t)y * texW + lineX] = variant == 0 ? 0.08f : 0.92f;

            std::vector<float> grid;
            CheckTrue("reduction: simulated", SimulateReduction(depth, texW, texH, sz.w, sz.h, a, b, grid));
            if (grid.size() != (size_t)kDepthGridMaxCells) continue;
            int coverageFails = 0, reachFails = 0, leaks = 0;
            for (int cy = 0; cy < kDepthGridHeight; ++cy)
                for (int cx = 0; cx < kDepthGridWidth; ++cx)
                {
                    const double fx0 = (double)cx * sz.w / kDepthGridWidth, fx1 = (double)(cx + 1) * sz.w / kDepthGridWidth;
                    const double fy0 = (double)cy * sz.h / kDepthGridHeight, fy1 = (double)(cy + 1) * sz.h / kDepthGridHeight;
                    float exact = -3.4e38f, reach = -3.4e38f;
                    for (int y = (int)floor(fy0) - 1; y <= (int)ceil(fy1); ++y)
                        for (int x = (int)floor(fx0) - 1; x <= (int)ceil(fx1); ++x)
                        {
                            if (x < 0 || y < 0 || x >= sz.w || y >= sz.h) continue;
                            const float v = a + b * depth[(size_t)y * texW + x];
                            if (x + 0.5 >= fx0 && x + 0.5 < fx1 && y + 0.5 >= fy0 && y + 0.5 < fy1 && v > exact) exact = v;
                            if (x + 1 > fx0 - 1.0 && x < fx1 + 1.0 && y + 1 > fy0 - 1.0 && y < fy1 + 1.0 && v > reach) reach = v;
                        }
                    const float g = grid[(size_t)cy * kDepthGridWidth + cx];
                    if (exact > -3.4e38f && g < exact - 1e-6f) ++coverageFails;
                    if (g > reach + 1e-6f) ++reachFails;
                    if (g >= 0.999f) ++leaks;
                }
            CheckTrue("reduction: every texel reaches its cell", coverageFails == 0);
            CheckTrue("reduction: nothing from further than one texel outside a cell", reachFails == 0);
            if (sz.wide) CheckTrue("reduction: the right eye never leaks into the left's grid", leaks == 0);
            if (coverageFails || reachFails || leaks)
                printf("    %dx%d%s variant %d: %d coverage, %d reach, %d leaks\n", sz.w, sz.h, sz.wide ? " wide" : "",
                       variant, coverageFails, reachFails, leaks);
        }
    }
}

// (g) The correlator's centre shift as a depth sample: right minus left in the eye images is s * W * (1 - C * invW) in
// every eye mode, W the width the whole game frame has in the images it compared, so InvWFromDisparity inverts it; the
// opposite sign convention is the same with d negated.
static void TestCorrelatorConversion()
{
    printf("(g) correlator conversion\n");
    const float invWs[] = { 0.f, 0.002f, 0.05f, 0.1f, 0.7f };
    const float widths[] = { 1920.f, 1280.f, 3840.f };
    for (float s : kSeps) for (float C : kConvs) for (float invW : invWs) for (float W : widths) for (int mode = 0; mode < 3; ++mode)
    {
        if (s <= 0.f || C <= 0.f) continue;
        float e[2];
        EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
        const double d = (NdcShift(e[1], C, invW) - NdcShift(e[0], C, invW)) * W * 0.5;
        CheckClose("d = s * W * (1 - C * invW)", d, (double)s * W * (1.0 - (double)C * invW), s * W * (1.0 + C * invW), 1e-5);
        const double back = invW;
        CheckClose("InvWFromDisparity inverts it", InvWFromDisparity((float)d, DisparityRightMinusLeft, s, C, W), back,
                   1.0 / C, 1e-4);
        CheckClose("left minus right: the same with d negated",
                   InvWFromDisparity((float)-d, DisparityLeftMinusRight, s, C, W), back, 1.0 / C, 1e-4);
        // Display scaling: the images compared are the scaled ones, so W is the frame's width at that scale.
        const EyeImageGeometry g = MakeEyeImageGeometry(0, 0, 2560, 1440, 1920, 1920);
        const double dScaled = (NdcShift(e[1], C, invW) - NdcShift(e[0], C, invW)) * g.frameWidth * 0.5;
        CheckClose("scaled: W is the frame's width in the scaled image",
                   InvWFromDisparity((float)dScaled, DisparityRightMinusLeft, s, C, g.frameWidth), back, 1.0 / C, 1e-4);
    }
    CheckTrue("no separation: no sample", !IsDepthSample(InvWFromDisparity(10.f, DisparityRightMinusLeft, 0.f, 5.f, 1920.f)));
}

// (h) The laser sight lands where the world point under it lands in each eye: for a point projected through the
// fixed-function stereo matrix of each eye, OverlayCentre at that point's depth equals the point's position in that
// eye's image, in every eye mode, without and with display scaling (including a crop), and on the screen plane both
// eyes are on the aim point.
static void TestCrosshair()
{
    printf("(h) crosshair placement\n");
    NamedProjection projs[8];
    GameProjections(projs);
    const double* P = projs[0].m;
    struct Layout { long gameW, gameH, srcL, srcT, srcR, srcB, dstL, dstT, dstR, dstB; };
    const Layout layouts[] = {
        { 1920, 1080, 0, 0, 1920, 1080, 0, 0, 1920, 1080 },          // no scaling
        { 1920, 1080, 0, 0, 1920, 1080, 0, 1080, 1920, 2160 },        // the right eye of a wide target: offset rect
        { 1280, 720, 0, 0, 1280, 720, 0, 0, 2560, 1440 },             // scaled up
        { 1920, 1080, 240, 0, 1680, 1080, 0, 0, 1440, 1080 },         // cropped to 4:3 (touch from outside)
        { 1280, 1024, 0, 0, 1280, 1024, 285, 0, 1635, 1080 },         // pillarboxed
    };
    for (const Layout& L : layouts) for (float s : kSeps) for (float C : kConvs) for (int mode = 0; mode < 3; ++mode)
    {
        if (s <= 0.f || C <= 0.f) continue;
        const EyeImageGeometry g = MakeEyeImageGeometry(L.dstL, L.dstT, L.dstR, L.dstB, L.srcR - L.srcL, L.gameW);
        float e[2];
        EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
        for (double d : kDepths)
        {
            double v[4], mono[4];
            ViewPoint(P, d, v);
            MulPoint(v, P, mono);
            const double monoPx = (mono[0] / mono[3] * 0.5 + 0.5) * L.gameW;
            const double aimX = (monoPx - L.srcL) / (L.srcR - L.srcL);
            for (int eye = 0; eye < 2; ++eye)
            {
                Camera cam;
                BuildCamera(e[eye], C, P, P, cam);
                double FP[16], st[4];
                FixedFunctionMatrix(cam, 1.0, 0.0, FP);
                MulPoint(v, FP, st);
                const double eyePx = (st[0] / st[3] * 0.5 + 0.5) * L.gameW;
                const double wantX = L.dstL + (eyePx - L.srcL) * (L.dstR - L.dstL) / (L.srcR - L.srcL);
                const float invW = (float)(1.0 / d);
                const float shift = CrosshairPixelOffset(e[eye], C, invW, g.frameWidth);
                const float k = OverlayLimitScale((EyeMode)mode);
                const bool clamped = fabsf(shift) > k * (C * invW > 1.f ? kOverlayLimitNear : kOverlayLimitBehind) * g.frameWidth;
                float x, y;
                OverlayCentre(g, e[eye], C, invW, (EyeMode)mode, (float)aimX, 0.5f, x, y);
                if (!clamped)
                    CheckClose("sight on the world point in this eye", x, wantX, g.frameWidth, 2e-5);
                else
                    CheckTrue("a clamped sight stays on the world point's side of the aim point",
                              (x - (g.dstLeft + aimX * g.dstWidth)) * (wantX - (g.dstLeft + aimX * g.dstWidth)) >= 0.0);
                CheckClose("sight y at the aim point", y, g.dstTop + 0.5 * g.dstHeight, g.dstHeight, 1e-6);
                if (e[eye] == 0.f)
                    CheckClose("the eye that is the game's camera: no shift", x, g.dstLeft + aimX * g.dstWidth, g.frameWidth, 1e-6);
            }
        }
        float xs[2], y;
        for (int eye = 0; eye < 2; ++eye) OverlayCentre(g, e[eye], C, 1.f / C, (EyeMode)mode, 0.5f, 0.5f, xs[eye], y);
        CheckClose("screen plane: left eye on the aim point", xs[0], g.dstLeft + 0.5 * g.dstWidth, g.frameWidth, 1e-6);
        CheckClose("screen plane: right eye on the aim point", xs[1], g.dstLeft + 0.5 * g.dstWidth, g.frameWidth, 1e-6);
    }
}

// (i) The per-eye sampling bias: what lies at the undisplaced aim point is found EyeSampleOffset further along in the
// left eye's depth buffer, as fractions of its width, for both driver projections; AimInvW with that offset reads it,
// and without the offset misses it.
static void TestEyeSampleOffset()
{
    printf("(i) per-eye aim offset\n");
    NamedProjection projs[8];
    GameProjections(projs);
    for (int p = 0; p < 2; ++p) for (float s : kSeps) for (float C : kConvs) for (int mode = 0; mode < 3; ++mode)
    {
        const double* P = projs[p].m;
        double DP[16];
        SyntheticProjection(16.0 / 9.0, DP);
        float e[2];
        EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
        DepthMap synth;
        SyntheticDepthMap((float)DP[10], 0.f, 1.f, synth);
        for (double d : kDepths)
        {
            double v[4], mono[4];
            ViewPoint(P, d, v);
            MulPoint(v, P, mono);
            // Game projection: the left eye's fixed-function image of the point.
            Camera cam;
            BuildCamera(e[0], C, P, P, cam);
            double FP[16], st[4];
            FixedFunctionMatrix(cam, 1.0, 0.0, FP);
            MulPoint(v, FP, st);
            const double moved = (st[0] / st[3] - mono[0] / mono[3]) * 0.5;
            CheckClose("game projection: the left image is displaced by EyeSampleOffset",
                       EyeSampleOffset(e[0], C, (float)(1.0 / d)), moved, fabs(e[0]) * (1.0 + fabs(C) / d) + 1e-9, 1e-4);
            // Synthetic driver projection: the dp4 shift of the same point, at the invW its stored depth maps to.
            if (mono[2] < 0.0 || mono[2] > mono[3]) continue;
            Camera camS;
            BuildCamera(e[0], C, DP, P, camS);
            double m31, m41;
            Dp4Constants(camS, 1.0, 0.0, m31, m41);
            const float invW = DepthToInvW(synth, (float)(mono[2] / mono[3]));
            CheckClose("synthetic: the left image is displaced by EyeSampleOffset", EyeSampleOffset(e[0], C, invW),
                       0.5 * (m31 * mono[2] + m41 * mono[3]) / mono[3], fabs(e[0]) * (1.0 + fabs(C)) + 1e-9, 1e-4);
        }
    }

    // On a grid: a near band where the left eye shows the object under the aim point.
    const float s = 0.075f, C = 10.f;
    float eL, eR;
    EyeSeparations(s, EyeLeftOnly, eL, eR);
    const float bandInvW = 0.01f;                  // far: the displacement is nearly the full -2s
    const float offset = EyeSampleOffset(eL, C, bandInvW);
    std::vector<float> cells((size_t)kDepthGridMaxCells, 0.f);
    const int bandCentre = (int)floorf((0.5f + offset) * kDepthGridWidth);
    for (int y = 0; y < kDepthGridHeight; ++y)
        for (int x = bandCentre - 2; x <= bandCentre + 2; ++x) cells[(size_t)y * kDepthGridWidth + x] = bandInvW;
    const DepthGrid grid = MakeDepthGrid(cells.data(), kDepthGridWidth, kDepthGridHeight, kDepthGridWidth, 0.f);
    CheckClose("AimInvW with the offset reads the object", AimInvW(grid, FullFrame(), offset), bandInvW, bandInvW, 1e-6);
    CheckTrue("AimInvW without it misses", !IsDepthSample(AimInvW(grid, FullFrame(), 0.f)));
}

int main()
{
    TestFixedFunctionGameProjection();
    TestFixedFunctionSyntheticDriver();
    TestShaderConvergenceShift();
    TestMethod2();
    TestDepthMaps();
    TestShaderDrawUnits();
    TestConvergenceFloor();
    TestReduction();
    TestCorrelatorConversion();
    TestCrosshair();
    TestEyeSampleOffset();
    TestDepthCopyValues();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

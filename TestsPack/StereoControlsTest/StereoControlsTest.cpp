/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of Shared/StereoControls.h: the clip-space pair (separation, convergence) reproduces what each
// backend's legacy math (StereoBase, One_div_ZPS) draws, and DX9's A and B terms built from the pair are the ones
// the legacy code built. The legacy formulas are written out again here, in double, from the backend sources; the
// test must not reuse the code it is checking. Build and run: TestsPack\StereoControlsTest\run.bat

#include <stdio.h>
#include <math.h>
#include <string.h>

#include "../../Shared/StereoControls.h"

using namespace wiz3d::stereo;

static int g_failures = 0;
static int g_checks   = 0;

// Relative to `scale`, the size of the terms that were added to make the value.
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

// Reference linear algebra, row-vector D3D style: a point is a row, transforms compose left to right, m[r*4+c] is
// _(r+1)(c+1) and the w-producing column is c == 3.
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

// Gauss-Jordan with partial pivoting.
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

static void PerspectiveLH(double xScale, double yScale, double zn, double zf, double* m)
{
    memset(m, 0, 16 * sizeof(double));
    m[0]  = xScale;                 // _11
    m[5]  = yScale;                 // _22
    m[10] = zf / (zf - zn);         // _33
    m[11] = 1.0;                    // _34
    m[14] = -zn * zf / (zf - zn);   // _43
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

// The projection the DX9 driver substitutes when the game gives it none (BaseStereoRenderer_Main.cpp, "Our Projection
// matrix"; GlobalData.h DEFAULT_FOV / DEFAULT_ZNEAR / DEFAULT_ZFAR).
static const double kDefaultFov   = 3.14159265358979323846 / (3.0 + 1.0 / 3.0);   // 54 degrees
static const double kDefaultZNear = 1.0;
static const double kDefaultZFar  = 1e7;

static void SyntheticProjection(double aspect, double* m)
{
    const double yScale = 1.0 / tan(kDefaultFov / 2.0);
    PerspectiveLH(yScale / aspect, yScale, kDefaultZNear, kDefaultZFar, m);
}

// ---------------------------------------------------------------------------------------------------------------
// Legacy DX9, CBaseStereoRenderer::UpdateProjectionMatrix: A and B for the left ([0]) and right ([1]) eye.
static void LegacyDx9AB(double stereoBase, double oneDivZps, int separationMode, const double* DP, double maxZ,
                        double A[2], double B[2])
{
    double cameraShift = stereoBase * 0.5;
    const double zn = -DP[14] / DP[10];
    if (zn < 0.0) oneDivZps *= -1.0;               // "Right handed coordinate system"
    if (DP[0] < 0.0) cameraShift = -cameraShift;   // "Negative aspect ratio"
    const double scale = maxZ > 0.01 ? 1.0 / maxZ : 1.0;
    switch (separationMode)
    {
    case 0:  A[0] = -cameraShift * oneDivZps;       B[0] = cameraShift * scale;        break;
    case 1:  A[0] = 0.0;                            B[0] = 0.0;                        break;
    default: A[0] = -2.0 * cameraShift * oneDivZps; B[0] = 2.0 * cameraShift * scale;  break;
    }
    switch (separationMode)
    {
    case 0:  A[1] = -A[0];                          B[1] = -B[0];                      break;
    case 1:  A[1] = 2.0 * cameraShift * oneDivZps;  B[1] = -2.0 * cameraShift * scale; break;
    default: A[1] = 0.0;                            B[1] = 0.0;                        break;
    }
}

// The rest of the legacy DX9 chain: the stereo projection (rows 3 and 4 += A, B * row 1), CalculateMatrix's
// DP^-1 * stereo, and the two constants SetModifiedShaderConstants puts in {1, 0, m31, m41}.
static void LegacyDx9Dp4(const double* DP, double A, double B, double& m31, double& m41)
{
    double SP[16];
    memcpy(SP, DP, sizeof SP);
    for (int c = 0; c < 4; ++c)
    {
        SP[8 + c]  += A * DP[c];
        SP[12 + c] += B * DP[c];
    }
    double inv[16], T[16];
    Invert(DP, inv);
    Mul(inv, SP, T);
    m31 = T[8];
    m41 = T[12];
}

// ---------------------------------------------------------------------------------------------------------------

static void TestEyeSeparations()
{
    printf("eye modes\n");
    const float s = 0.05f;
    for (int mode = 0; mode < 3; ++mode)
    {
        float eL, eR;
        EyeSeparations(s, (EyeMode)mode, eL, eR);
        CheckClose("right minus left is 2 * separation", eR - eL, 2.0 * s, s);
    }
    float eL, eR;
    EyeSeparations(s, EyeSymmetric, eL, eR);
    CheckTrue("symmetric: left is negative, right positive", eL == -s && eR == s);
    EyeSeparations(s, EyeRightOnly, eL, eR);
    CheckTrue("right only: left is the game's camera", eL == 0.f && eR == 2.f * s);
    EyeSeparations(s, EyeLeftOnly, eL, eR);
    CheckTrue("left only: right is the game's camera", eL == -2.f * s && eR == 0.f);
}

// The three derived forms agree with the forward shift: the divided shift, the pixel shift, and an eye camera
// displaced by CameraOffset under an off-axis projection sheared by e.
static void TestDerivedForms()
{
    printf("derived forms\n");
    const double p00s[]  = { 0.75, 1.0, 1.3032, 1.81 };
    const float  seps[]  = { 0.01f, 0.05f, -0.05f, 0.15f };
    const float  convs[] = { 0.5f, 10.f, -25.f, 740.f };
    const double pts[][3] = { { 3.0, -2.0, 0.6 }, { -8.0, 1.0, 12.0 }, { 40.0, 9.0, 300.0 }, { 0.0, 0.0, 5000.0 } };
    for (double p00 : p00s) for (float e : seps) for (float c : convs) for (const double* v : pts)
    {
        const double w = v[2];
        const double fwd = ForwardShift(e, c, (float)w);
        CheckClose("ndc shift is the forward shift over w", NdcShift(e, c, (float)(1.0 / w)), fwd / w,
                   fabs(e) * (1.0 + fabs(c) / w));
        CheckClose("pixel shift is the ndc shift in half eye widths", PixelShift(e, c, (float)w, 1920.f),
                   fwd / w * 960.0, fabs(e) * (1.0 + fabs(c) / w) * 960.0);
        // Eye camera at +t along camera right sees the point at X - t; the off-axis shear adds e * Z.
        const double t = CameraOffset(e, c, (float)p00);
        CheckClose("displaced camera with shear equals the forward shift", p00 * (v[0] - t) + e * w,
                   p00 * v[0] + fwd, fabs(e) * (w + fabs(c)) + fabs(p00 * v[0]));
    }
    CheckClose("zero shift on the convergence plane", PixelShift(0.05f, 10.f, 10.f, 1920.f), 0.0, 1.0, 1e-4);
    CheckClose("an unknown depth is placed at infinity", PixelShift(0.05f, 10.f, 0.f, 1920.f), 0.05 * 960.0, 48.0);
    CheckClose("total background disparity is separation * width",
               PixelShift(0.05f, 10.f, 1e12f, 1920.f) - PixelShift(-0.05f, 10.f, 1e12f, 1920.f), 0.05 * 1920.0, 96.0);
}

// DX11 (Context11Proxy_Main.cpp: b = k * camXScale, m41 = -b * convergence, right eye only) and Vulkan
// (StereoParams.cpp: sep = k * P, conv = 1 / r; Constants.cpp: k * VKSeparationScale * P00). All three are
// k * xScale * (w - 1/r) on the right eye, differing only in which scale they pick.
static void TestLegacyRightEye()
{
    printf("legacy DX11 / Vulkan right eye\n");
    const double bases[]  = { 0.16, 0.6237, 5.0, 37.5 };
    const double rzps[]   = { 0.1, 0.5, 0.00135, -0.0014, -0.25 };
    const double scales[] = { 1.0, 0.005, 10.0 };
    const double xs[]     = { 0.75, 1.0, 1.2063, 1.81 };
    const double ws[]     = { 0.3, 4.0, 10.0, 250.0, 9000.0 };
    for (double S : bases) for (double r : rzps) for (double sc : scales) for (double x : xs)
    {
        Controls c;
        CheckTrue("converts", FromLegacy((float)S, (float)r, (float)sc, (float)x, c));
        float eL, eR;
        EyeSeparations(c.separation, EyeRightOnly, eL, eR);
        const double k = S * r * sc, b = k * x, m41 = -b * (1.0 / r);
        for (double w : ws)
            CheckClose("forward shift", ForwardShift(eR, c.convergence, (float)w), b * w + m41,
                       fabs(b) * (w + fabs(1.0 / r)));
        CheckTrue("left eye is untouched", eL == 0.f);
        CheckTrue("signs follow One_div_ZPS", (c.convergence < 0.f) == (r < 0.0) && (c.separation < 0.f) == (r < 0.0));
    }
    Controls c;
    CheckTrue("a zero One_div_ZPS has no equivalent", !FromLegacy(0.16f, 0.f, 1.f, 1.f, c));
}

// A and B from the pair are the legacy A and B, for every eye mode, both eyes, mirrored and right-handed driver
// projections, and a viewport MaxZ other than 1.
static void TestDx9AB()
{
    printf("DX9 A and B\n");
    double projs[5][16];
    PerspectiveLH(1.3032, 1.7321, 0.2, 1280.0, projs[0]);
    PerspectiveLH(-1.0, 1.7778, 0.1, 5000.0, projs[1]);      // "wrong negative aspect ratio"
    PerspectiveRH(0.9, 1.6, 0.5, 800.0, projs[2]);
    PerspectiveRH(-1.4, 1.9, 1.0, 100.0, projs[3]);
    SyntheticProjection(16.0 / 9.0, projs[4]);
    const double bases[] = { 0.16, 2.0, 37.5 };
    const double rzps[]  = { 0.1, 0.7, -0.0014 };
    const double maxZs[] = { 1.0, 0.5, 0.0 };
    for (const double* DP : projs) for (double S : bases) for (double r : rzps) for (double maxZ : maxZs)
        for (int mode = 0; mode < 3; ++mode)
        {
            double A[2], B[2];
            LegacyDx9AB(S, r, mode, DP, maxZ, A, B);
            Controls c;
            CheckTrue("converts", FromLegacyDx9((float)S, (float)r, (float)DP[0], (float)maxZ, c));
            float e[2];
            EyeSeparations(c.separation, (EyeMode)mode, e[0], e[1]);
            for (int eye = 0; eye < 2; ++eye)
            {
                float a, b;
                Dx9AB(e[eye], c.convergence, (float)DP[0], (float)DP[11], a, b);
                CheckClose("A", a, A[eye], S * fabs(r));
                CheckClose("B", b, B[eye], S * (maxZ > 0.01 ? 1.0 / maxZ : 1.0));
            }
        }
}

// The driver projection is the game's own (fixed-function games, and shader games that set one): the injected
// dp4 {1, 0, m31, m41} applies x += e * (w - C), with C in clip w.
static void TestDx9GameProjection()
{
    printf("DX9 with the game's projection\n");
    double projs[4][16];
    PerspectiveLH(1.3032, 1.7321, 0.2, 1280.0, projs[0]);
    PerspectiveLH(0.75, 1.3333, 3.0, 20000.0, projs[1]);
    PerspectiveRH(0.9, 1.6, 0.5, 800.0, projs[2]);
    PerspectiveLH(-1.0, 1.7778, 0.1, 5000.0, projs[3]);
    const float seps[]  = { 0.01f, 0.05f, 0.12f };
    const float convs[] = { 0.5f, 10.f, 250.f };
    const double depths[] = { 0.6, 4.0, 10.0, 90.0, 700.0 };
    for (const double* DP : projs) for (float s : seps) for (float C : convs) for (int mode = 0; mode < 3; ++mode)
    {
        float e[2];
        EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
        for (int eye = 0; eye < 2; ++eye)
        {
            float A, B;
            Dx9AB(e[eye], C, (float)DP[0], (float)DP[11], A, B);
            double m31, m41;
            LegacyDx9Dp4(DP, A, B, m31, m41);
            for (double d : depths)
            {
                const double view[4] = { 0.4 * d, -0.2 * d, DP[11] * d, 1.0 };   // in front of either handedness
                double clip[4];
                MulPoint(view, DP, clip);
                CheckClose("clip w is the view depth", clip[3], d, d, 1e-12);
                const double shift = m31 * clip[2] + m41 * clip[3];
                CheckClose("x += e * (w - C)", shift, ForwardShift(e[eye], C, (float)d), fabs(e[eye]) * (d + C), 1e-4);
            }
        }
    }
}

// The driver projection is the synthetic one and the game's is unknown to the driver. The shift after the divide is
// e * (1 - C * (1 - depth / Q)) for any game projection, and the separation at infinity is e whatever the game's
// field of view, the window's aspect ratio or the convergence. C counts the game's near plane.
static void TestDx9ShaderOnly()
{
    printf("DX9 shader-only\n");
    const double aspects[] = { 4.0 / 3.0, 16.0 / 9.0, 32.0 / 9.0 };
    struct Game { double xScale, yScale, zn, zf; };
    const Game games[] = { { 1.3032, 1.7321, 0.2, 1280.0 }, { 0.75, 1.3333, 3.0, 20000.0 }, { 1.81, 3.2, 0.05, 100000.0 },
                           { 1.0, 1.7778, 1.0, 1e7 } };
    const float seps[]  = { 0.01f, 0.05f, 0.12f };
    const float convs[] = { 0.5f, 10.f, 250.f };   // near-plane multiples
    for (double aspect : aspects) for (const Game& g : games) for (float s : seps) for (float C : convs)
        for (int mode = 0; mode < 3; ++mode)
        {
            double DP[16], PG[16];
            SyntheticProjection(aspect, DP);
            PerspectiveLH(g.xScale, g.yScale, g.zn, g.zf, PG);
            const float Q = (float)DP[10];
            float e[2];
            EyeSeparations(s, (EyeMode)mode, e[0], e[1]);
            for (int eye = 0; eye < 2; ++eye)
            {
                float A, B;
                Dx9AB(e[eye], C, (float)DP[0], (float)DP[11], A, B);
                double m31, m41;
                LegacyDx9Dp4(DP, A, B, m31, m41);
                CheckClose("dp4 z constant is e * C / Q", m31, e[eye] * C / Q, fabs(e[eye]) * C, 1e-4);
                CheckClose("dp4 w constant is e * (1 - C)", m41, e[eye] * (1.0 - C), fabs(e[eye]) * (1.0 + C), 1e-4);
                const double mults[] = { 1.5, 4.0, 10.0, 90.0, 700.0 };   // view depth in near planes
                for (double k : mults)
                {
                    const double d = k * g.zn;
                    if (d >= g.zf) continue;
                    const double view[4] = { 0.4 * d, -0.2 * d, d, 1.0 };
                    double clip[4];
                    MulPoint(view, PG, clip);
                    const double ndc = (m31 * clip[2] + m41 * clip[3]) / clip[3];
                    const double depth = clip[2] / clip[3];
                    CheckClose("ndc shift from stored depth, exactly",
                               ndc, Dx9ShaderOnlyNdcShift(e[eye], C, (float)depth, Q), fabs(e[eye]) * (1.0 + C), 1e-4);
                    // With far >> near this is e * (1 - C * near / w): the residue is e * C * depth-fraction terms
                    // of order near / far, plus the synthetic Q's 1e-7.
                    CheckClose("convergence counts the game's near plane",
                               ndc, e[eye] * (1.0 - C * g.zn / d), fabs(e[eye]) * (1.0 + C),
                               2.0 * g.zn / g.zf + 1e-4);
                }
                // At the far plane depth is 1: what is left is the separation, to the synthetic Q's 1e-7 * C.
                CheckClose("separation at the far plane is e", m31 * 1.0 + m41, e[eye], fabs(e[eye]) * (1.0 + C), 1e-4);
            }
        }

    // The legacy pair on this path, converted live, draws the same thing at every aspect ratio.
    for (double aspect : aspects)
    {
        double DP[16];
        SyntheticProjection(aspect, DP);
        const double S = 0.6237, r = 0.2858;
        double A[2], B[2];
        LegacyDx9AB(S, r, 0, DP, 1.0, A, B);
        Controls c;
        FromLegacyDx9((float)S, (float)r, (float)DP[0], 1.f, c);
        CheckClose("legacy separation on this path is S * r * 1.9626 / aspect / 2", c.separation,
                   S * r * (1.0 / tan(kDefaultFov / 2.0)) / aspect / 2.0, c.separation);
        CheckClose("legacy convergence on this path is 1 / r near planes", c.convergence, 1.0 / r, 1.0 / r);
    }
}

static void TestStaticConversion()
{
    printf("static conversion of stored presets\n");
    float c = 0.f;
    CheckTrue("converts", ConvergenceFromLegacy(0.1f, false, c));
    CheckClose("convergence is 1 / One_div_ZPS", c, 10.0, 10.0);
    CheckTrue("converts", ConvergenceFromLegacy(-0.001401f, false, c));
    CheckTrue("a negative One_div_ZPS keeps its sign", c < 0.f);
    CheckClose("negative convergence value", c, 1.0 / -0.001401, 714.0);
    CheckTrue("converts", ConvergenceFromLegacy(-0.0794f, true, c));
    CheckClose("method 2 squares One_div_ZPS", c, 0.0794 * 0.0794, 0.0063);
    CheckTrue("a zero One_div_ZPS has no equivalent", !ConvergenceFromLegacy(0.f, false, c));
    CheckTrue("nor squared", !ConvergenceFromLegacy(0.f, true, c));
}

// The snapshot's rule for a published depth-assist value: auto-convergence never renders above manual (a value
// published before a switch to a nearer preset is held to it); autofocus is not bounded by manual; a negative preset
// or nothing published is manual.
static void TestAssistedConvergence()
{
    printf("published depth-assist convergence\n");
    CheckTrue("auto-convergence under manual: the published value", AssistedConvergence(20.f, 4.f, true) == 4.f);
    CheckTrue("auto-convergence at manual", AssistedConvergence(20.f, 20.f, true) == 20.f);
    CheckTrue("auto-convergence above manual (stale, from a farther preset): manual",
              AssistedConvergence(5.f, 8.f, true) == 5.f);
    CheckTrue("switched to a farther preset: the pulled-in value carries on", AssistedConvergence(40.f, 4.f, true) == 4.f);
    CheckTrue("autofocus above manual: the published value", AssistedConvergence(5.f, 8.f, false) == 8.f);
    CheckTrue("autofocus under manual", AssistedConvergence(20.f, 4.f, false) == 4.f);
    CheckTrue("nothing published: manual", AssistedConvergence(20.f, 0.f, true) == 20.f &&
                                           AssistedConvergence(20.f, 0.f, false) == 20.f);
    CheckTrue("a negative published value: manual", AssistedConvergence(20.f, -4.f, false) == 20.f);
    const float nan = (float)sqrt(-1.0);
    volatile float big = 3e38f;
    const float inf = big * 10.f;
    CheckTrue("a NaN published value: manual", AssistedConvergence(20.f, nan, false) == 20.f);
    CheckTrue("an infinite published value: manual", AssistedConvergence(20.f, inf, false) == 20.f &&
                                                     AssistedConvergence(20.f, inf, true) == 20.f);
    CheckTrue("a negative preset: manual, whatever was published",
              AssistedConvergence(-20.f, 4.f, true) == -20.f && AssistedConvergence(-20.f, 4.f, false) == -20.f);
    CheckTrue("a zero preset: manual", AssistedConvergence(0.f, 4.f, false) == 0.f);
}

int main()
{
    TestAssistedConvergence();
    TestEyeSeparations();
    TestDerivedForms();
    TestLegacyRightEye();
    TestDx9AB();
    TestDx9GameProjection();
    TestDx9ShaderOnly();
    TestStaticConversion();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

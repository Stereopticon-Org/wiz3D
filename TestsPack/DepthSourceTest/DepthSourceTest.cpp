/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of Shared/DepthSource.h: the stored-depth map returns 1/distance for real projections pushed through
// real viewports, the DX9 shader-only map reproduces the shift the injected code applies, the grid statistics reject
// what they must and honour the region and the displayed crop, and the correlator fallback inverts the model. The
// projections and the model are written out again here, in double. Build and run: TestsPack\DepthSourceTest\run.bat

#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "../../Shared/DepthSource.h"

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

static float MakeInf()
{
    volatile float big = 3e38f;
    return big * 10.f;
}

static const double kNaN = sqrt(-1.0);
static const float  kInfF = MakeInf();

// ---------------------------------------------------------------------------------------------------------------
// Projections, row-vector D3D style: m[r*4+c] is _(r+1)(c+1); a view point (x, y, z, 1) gives clip z from _33 and _43
// and clip w from _34 (+1 left-handed, -1 right-handed, so w is the view depth either way).

struct Proj
{
    const char* name;
    double m33, m43, m34;
    double zn, zf;   // zf 0 for an infinite far plane
};

static Proj StandardLH(double n, double f)
{
    Proj p = { "standard LH", f / (f - n), -n * f / (f - n), 1.0, n, f };
    return p;
}
static Proj StandardRH(double n, double f)
{
    Proj p = { "standard RH", f / (n - f), n * f / (n - f), -1.0, n, f };
    return p;
}
// Near and far swapped: depth 1 at the near plane, 0 at the far.
static Proj ReversedLH(double n, double f)
{
    Proj p = { "reversed LH", n / (n - f), f * n / (f - n), 1.0, n, f };
    return p;
}
static Proj InfiniteLH(double n)           { Proj p = { "infinite LH", 1.0, -n, 1.0, n, 0.0 }; return p; }
static Proj ReversedInfiniteLH(double n)   { Proj p = { "reversed infinite LH", 0.0, n, 1.0, n, 0.0 }; return p; }
static Proj ReversedInfiniteRH(double n)   { Proj p = { "reversed infinite RH", 0.0, n, -1.0, n, 0.0 }; return p; }

// Clip z and w of a view point at distance d in front of the camera.
static void Project(const Proj& p, double d, double& z, double& w)
{
    const double vz = d * p.m34;   // in front for either handedness
    z = vz * p.m33 + p.m43;
    w = vz * p.m34;
}

// The z row as stereo::SceneZRow reports it (ZRowOf with the w column normalised): depth = m22 + m23 / w.
static void ZRow(const Proj& p, double& m22, double& m23)
{
    m22 = p.m33 / p.m34;
    m23 = p.m43;
}

// ---------------------------------------------------------------------------------------------------------------

static void TestTiming()
{
    printf("frame timing\n");
    CheckClose("the 60 Hz rate at a 60 Hz frame", RateForDt(0.2f, 1.f / 60.f), 0.2, 0.2, 1e-5);
    const float dts[] = { 1.f / 500.f, 1.f / 240.f, 1.f / 60.f, 1.f / 30.f, 0.1f };
    const float rates[] = { 0.05f, 0.14f, 0.25f, 0.9f };
    for (float r : rates) for (float dt : dts)
    {
        const double half = RateForDt(r, dt * 0.5f);
        CheckClose("two half frames close what one frame does", 1.0 - (1.0 - half) * (1.0 - half), RateForDt(r, dt),
                   1.0, 1e-5);
    }
    CheckTrue("a rate of 0 never moves", RateForDt(0.f, 0.1f) == 0.f);
    CheckTrue("a rate of 1 always lands", RateForDt(1.f, 0.001f) == 1.f);
    CheckTrue("a zero delta is a 60 Hz frame", SanitizeDt(0.f) == kFrameDtDefault);
    CheckTrue("a negative delta is a 60 Hz frame", SanitizeDt(-1.f) == kFrameDtDefault);
    CheckTrue("a NaN delta is a 60 Hz frame", SanitizeDt((float)kNaN) == kFrameDtDefault);
    CheckTrue("a hitch is capped", SanitizeDt(3.f) == kFrameDtMax);
    CheckTrue("an ordinary delta passes", SanitizeDt(0.004f) == 0.004f);
    CheckTrue("finite", StereoIsFinite(1.f) && StereoIsFinite(0.f) && StereoIsFinite(-3e38f));
    CheckTrue("not finite", !StereoIsFinite((float)kNaN) && !StereoIsFinite(kInfF) && !StereoIsFinite(-kInfF));
    CheckTrue("a depth sample: finite and not negative, 0 included",
              IsDepthSample(0.f) && IsDepthSample(3.f) && !IsDepthSample(kNoDepthSample) &&
              !IsDepthSample((float)kNaN) && !IsDepthSample(kInfF));
}

// Points at known distances, through the projection and a viewport depth range, stored as float, come back as
// 1/distance through the map built from the z row and the range.
static void TestDepthMap()
{
    printf("depth map\n");
    const Proj projs[] = { StandardLH(0.1, 1000.0), StandardLH(3.0, 20000.0), StandardRH(0.5, 800.0),
                           ReversedLH(0.1, 5000.0), ReversedLH(1.0, 100.0), InfiniteLH(0.2), ReversedInfiniteLH(0.05),
                           ReversedInfiniteRH(0.3) };
    const float ranges[][2] = { { 0.f, 1.f }, { 0.1f, 0.9f }, { 0.f, 0.5f }, { 0.25f, 0.75f }, { 1.f, 0.f } };
    const double mults[] = { 1.0, 1.5, 3.0, 10.0, 47.0, 300.0, 2000.0, 9000.0 };
    for (const Proj& p : projs) for (const float* r : ranges)
    {
        double m22, m23;
        ZRow(p, m22, m23);
        DepthMap ofDepth, map;
        CheckTrue("z row builds", DepthMapFromZRow((float)m22, (float)m23, ofDepth));
        CheckTrue("range composes", DepthMapWithDepthRange(ofDepth, r[0], r[1], map));
        // Float rounding of m22 and m23, of the composition and of the stored value, relative to the size of the
        // terms combined (an inverted range on a standard projection makes a from 1/n - 1/n).
        const double scale = (fabs(ofDepth.a) + fabs(ofDepth.b)) * (1.0 + (fabs(r[0]) + fabs(r[1])) / fabs(r[1] - r[0]));
        for (double k : mults)
        {
            const double d = k * p.zn;
            if (p.zf > 0.0 && d > p.zf) continue;
            double z, w;
            Project(p, d, z, w);
            CheckClose("clip w is the distance", w, d, d, 1e-12);
            const double depth = z / w;
            const float stored = (float)(r[0] + depth * (r[1] - r[0]));
            const double got = DepthToInvW(map, stored);
            CheckClose(p.name, got, 1.0 / d, scale, 4e-7);
        }
        // Where the buffer is cleared: the far plane for a finite projection, infinity (0) for an infinite one.
        const bool reversed = m23 > 0.0;   // depth falls as w grows
        const float clear = reversed ? r[0] : r[1];
        const double atClear = DepthToInvW(map, clear);
        const double want = p.zf > 0.0 ? 1.0 / p.zf : 0.0;
        CheckClose("the clear depth is the far plane", atClear, want, scale, 4e-7);
        const float sky = SkyInvW(map, clear);
        CheckTrue("sky threshold covers the clear depth", sky >= (float)atClear && sky <= (float)(want * 1.002 + 1e-6));
        CheckClose("the near plane through the range", NearPlaneInvW(map, r[0], r[1]), 1.0 / p.zn, scale, 4e-7);
    }
    // The near plane: 0 for a map that has none.
    const DepthMap nanMap = { (float)kNaN, 1.f }, behind = { -1.f, 0.5f }, flat0 = { 0.f, 0.f };
    CheckTrue("no near plane through a NaN map", NearPlaneInvW(nanMap, 0.f, 1.f) == 0.f);
    CheckTrue("no near plane where both ends are behind the camera", NearPlaneInvW(behind, 0.f, 1.f) == 0.f);
    CheckTrue("no near plane at infinity", NearPlaneInvW(flat0, 0.f, 1.f) == 0.f);
    const DepthMap inf = { kInfF, 0.f };
    CheckTrue("no near plane through an infinite map", NearPlaneInvW(inf, 0.f, 1.f) == 0.f);
    DepthMap m;
    CheckTrue("a z row with no 1/w term has no map", !DepthMapFromZRow(1.f, 0.f, m));
    CheckTrue("a NaN z row has no map", !DepthMapFromZRow((float)kNaN, 1.f, m));
    CheckTrue("an infinite z row has no map", !DepthMapFromZRow(0.f, kInfF, m));
    DepthMap one = { 1.f, 1.f };
    CheckTrue("an empty depth range has no map", !DepthMapWithDepthRange(one, 0.5f, 0.5f, m));
    CheckTrue("a NaN depth range has no map", !DepthMapWithDepthRange(one, 0.f, (float)kNaN, m));
}

// DX9 shader-only: the map from the synthetic Q gives the invW whose NdcShift is exactly the shift the injected
// instructions apply, for any game projection and viewport, and that invW counts the game's near plane.
static void TestDx9ShaderOnly()
{
    printf("DX9 shader-only depth map\n");
    const float Q = (float)(1e7 / (1e7 - 1.0));   // the synthetic projection's _33: near 1, far 1e7
    const Proj games[] = { StandardLH(0.2, 1280.0), StandardLH(3.0, 20000.0), StandardLH(0.05, 100000.0),
                           StandardRH(1.0, 50000.0) };
    const float ranges[][2] = { { 0.f, 1.f }, { 0.f, 0.5f }, { 0.1f, 0.9f } };
    const float seps[] = { 0.01f, 0.05f, -0.05f, 0.12f };
    const float convs[] = { 0.5f, 10.f, 250.f };
    const double mults[] = { 1.5, 4.0, 10.0, 90.0, 700.0 };
    for (const Proj& g : games) for (const float* r : ranges)
    {
        DepthMap map;
        CheckTrue("range composes", DepthMapWithDepthRange(Dx9ShaderOnlyDepthMap(Q), r[0], r[1], map));
        CheckClose("the near plane is one near-plane multiple", NearPlaneInvW(map, r[0], r[1]), 1.0, 1.0, 1e-6);
        for (double k : mults)
        {
            const double d = k * g.zn;
            double z, w;
            Project(g, d, z, w);
            const double depth = z / w;
            const float stored = (float)(r[0] + depth * (r[1] - r[0]));
            const float invW = DepthToInvW(map, stored);
            for (float e : seps) for (float C : convs)
                CheckClose("NdcShift of the map is the injected shift", NdcShift(e, C, invW),
                           Dx9ShaderOnlyNdcShift(e, C, (float)depth, Q), fabs(e) * (1.0 + C), 2e-5);
            // 1 - depth / Q = near / d up to terms of order near / far, and the float rounding of the stored depth.
            CheckClose("invW counts the game's near plane", invW, 1.0 / k, 1.0, 2.0 * g.zn / g.zf + 5e-7);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Grid statistics.

static float g_grid[kDepthGridMaxCells];

static void Fill(float v)
{
    for (int i = 0; i < kDepthGridMaxCells; ++i) g_grid[i] = v;
}

static void Block(int x0, int y0, int w, int h, float v)
{
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x) g_grid[y * kDepthGridWidth + x] = v;
}

static DepthGrid Grid(float sky = 0.f)
{
    return MakeDepthGrid(g_grid, kDepthGridWidth, kDepthGridHeight, kDepthGridWidth, sky);
}

static unsigned g_rng = 12345u;
static unsigned Rand() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng >> 8; }

static int CompareDesc(const void* a, const void* b)
{
    const float x = *(const float*)a, y = *(const float*)b;
    return x > y ? -1 : (x < y ? 1 : 0);
}

static void TestSelection()
{
    printf("selection\n");
    float a[300], sorted[300], work[300];
    const int sizes[] = { 1, 2, 3, 4, 5, 7, 16, 33, 100, 300 };
    for (int trial = 0; trial < 40; ++trial)
        for (int n : sizes)
        {
            const int distinct = 1 + (int)(Rand() % (trial % 4 == 0 ? 3u : 1000u));   // some with many duplicates
            for (int i = 0; i < n; ++i) a[i] = (float)(Rand() % (unsigned)distinct) * 0.25f;
            memcpy(sorted, a, n * sizeof(float));
            qsort(sorted, n, sizeof(float), CompareDesc);
            bool ok = true;
            for (int k = 0; k < n; ++k)
            {
                memcpy(work, a, n * sizeof(float));
                if (wiz3d::stereo::detail::KthLargest(work, n, k) != sorted[k]) ok = false;
            }
            CheckTrue("k-th largest matches a sort", ok);
        }
    for (int i = 0; i < 64; ++i) a[i] = (float)i;
    memcpy(work, a, 64 * sizeof(float));
    CheckTrue("ascending input", wiz3d::stereo::detail::KthLargest(work, 64, 0) == 63.f);
    for (int i = 0; i < 64; ++i) a[i] = (float)(64 - i);
    memcpy(work, a, 64 * sizeof(float));
    CheckTrue("descending input", wiz3d::stereo::detail::KthLargest(work, 64, 63) == 1.f);
}

static void TestNearest()
{
    printf("nearest\n");
    const FrameRect full = FullFrame();
    Fill(0.1f);
    CheckClose("uniform", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);

    // The default region is cells 5..58 x 2..33: 54 x 32 = 1728 cells, rank 34.
    Fill(0.1f);
    Block(32, 18, 1, 1, 50.f);
    CheckClose("one hot cell is rejected", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(20, 10, 5, 5, 0.5f);   // 25 cells, under the rank
    CheckClose("an object under 2% of the region is rejected", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(20, 10, 6, 6, 0.5f);   // 36 cells, over it
    CheckClose("an object over 2% of the region counts", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);
    Fill(0.1f);
    Block(20, 10, 8, 8, 0.5f);
    Block(40, 10, 1, 1, 9.f);
    CheckClose("the nearest object, not a hot cell nearer still", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);
    CheckClose("percentile 0 is the maximum", NearestInvW(Grid(), full, NearestRoi(), 0.f), 9.0, 9.0, 1e-6);
    CheckClose("percentile 1 is the minimum", NearestInvW(Grid(), full, NearestRoi(), 1.f), 0.1, 0.1, 1e-6);

    // The region of interest.
    Fill(0.1f);
    Block(0, 4, 5, 20, 0.5f);    // 100 cells in the left margin, columns 0..4
    CheckClose("the left margin is outside the region", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    CheckClose("a full-frame region sees it", NearestInvW(Grid(), full, full), 0.5, 0.5, 1e-6);
    Fill(0.1f);
    Block(5, 4, 5, 20, 0.5f);    // columns 5..9: inside
    CheckClose("just inside the left edge of the region", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);
    Fill(0.1f);
    Block(59, 4, 5, 20, 0.5f);   // columns 59..63: outside
    CheckClose("the right margin is outside the region", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(10, 0, 40, 2, 0.5f);   // rows 0..1: outside
    CheckClose("the top margin is outside the region", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(10, 34, 40, 2, 0.5f);  // rows 34..35: outside
    CheckClose("the bottom margin is outside the region", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(10, 33, 40, 1, 0.5f);  // row 33: inside
    CheckClose("the last row of the region", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);

    // Each edge of the region to the cell, with percentile 0 (the maximum) so one cell decides.
    struct Edge { int x, y; bool inside; };
    const Edge edges[] = { { 4, 18, false }, { 5, 18, true }, { 58, 18, true }, { 59, 18, false },
                           { 30, 1, false }, { 30, 2, true }, { 30, 33, true }, { 30, 34, false } };
    for (const Edge& e : edges)
    {
        Fill(0.1f);
        Block(e.x, e.y, 1, 1, 0.9f);
        CheckClose(e.inside ? "a cell just inside the region" : "a cell just outside the region",
                   NearestInvW(Grid(), full, NearestRoi(), 0.f), e.inside ? 0.9 : 0.1, 1.0, 1e-6);
    }

    // The displayed crop: the middle 75% of the grid's width. The region then spans cells 12..51.
    const Edge cropEdges[] = { { 11, 18, false }, { 12, 18, true }, { 51, 18, true }, { 52, 18, false } };
    for (const Edge& e : cropEdges)
    {
        Fill(0.1f);
        Block(e.x, e.y, 1, 1, 0.9f);
        CheckClose(e.inside ? "a cell just inside the cropped region" : "a cell just outside the cropped region",
                   NearestInvW(Grid(), MakeFrameRect(0.125f, 0.f, 0.875f, 1.f), NearestRoi(), 0.f),
                   e.inside ? 0.9 : 0.1, 1.0, 1e-6);
    }
    const FrameRect crop = MakeFrameRect(0.125f, 0.f, 0.875f, 1.f);
    Fill(0.1f);
    Block(6, 4, 6, 20, 0.5f);    // columns 6..11: in the uncropped region, not in the cropped one
    CheckClose("uncropped, the object counts", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);
    CheckClose("cropped away, it does not", NearestInvW(Grid(), crop), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(12, 4, 4, 20, 0.5f);
    CheckClose("cropped, the region's first column counts", NearestInvW(Grid(), crop), 0.5, 0.5, 1e-6);
    Fill(0.1f);
    Block(52, 4, 4, 20, 0.5f);
    CheckClose("cropped, the column after the region does not", NearestInvW(Grid(), crop), 0.1, 0.1, 1e-6);
    const FrameRect cropV = MakeFrameRect(0.f, 0.25f, 1.f, 0.75f);   // a vertical crop: region rows 10..26
    Fill(0.1f);
    Block(10, 5, 40, 4, 0.5f);   // rows 5..8
    CheckClose("cropped vertically away", NearestInvW(Grid(), cropV), 0.1, 0.1, 1e-6);
    Block(10, 10, 40, 1, 0.5f);
    CheckClose("cropped vertically, inside", NearestInvW(Grid(), cropV), 0.5, 0.5, 1e-6);

    // Sky, garbage and thresholds. All sky is nothing near (0), so auto-convergence relaxes; only a region with no
    // finite cell is no sample (kNoDepthSample), which it holds through.
    Fill(0.f);
    CheckTrue("all sky is nothing near, not no sample", NearestInvW(Grid(), full) == 0.f);
    Fill(-0.3f);
    CheckTrue("negative cells are sky", NearestInvW(Grid(), full) == 0.f);
    Fill((float)kNaN);
    CheckTrue("all NaN is no sample", NearestInvW(Grid(), full) == kNoDepthSample);
    Block(5, 2, 54, 32, 0.f);    // exactly the default region
    CheckTrue("sky in the region, NaN only outside it: nothing near", NearestInvW(Grid(), full) == 0.f);
    Fill(0.f);
    Block(5, 2, 54, 32, (float)kNaN);
    CheckTrue("NaN in the region, sky only outside it: no sample", NearestInvW(Grid(), full) == kNoDepthSample);
    Block(30, 15, 1, 1, 0.f);
    CheckTrue("one sky cell among NaN: nothing near", NearestInvW(Grid(), full) == 0.f);
    Fill(0.1f);
    for (int i = 0; i < kDepthGridMaxCells; i += 3) g_grid[i] = (float)kNaN;
    CheckClose("NaN cells are ignored", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(20, 10, 10, 10, kInfF);
    CheckClose("infinite cells are ignored", NearestInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.f);
    Block(20, 10, 4, 4, 0.5f);   // 16 sky-surrounded cells: under the rank of the 1728
    CheckTrue("mostly sky: nothing near enough counts, which is 0", NearestInvW(Grid(), full) == 0.f);
    Block(20, 10, 8, 8, 0.5f);
    CheckClose("mostly sky with a large object", NearestInvW(Grid(), full), 0.5, 0.5, 1e-6);
    Fill(0.001f);                // a finite far plane's clear depth
    CheckTrue("cells at the sky threshold are sky", NearestInvW(Grid(0.0011f), full) == 0.f);
    Block(20, 10, 8, 8, 0.1f);
    CheckClose("an object over a far-plane sky", NearestInvW(Grid(0.0011f), full), 0.1, 0.1, 1e-6);
    Fill(0.001f);
    Block(20, 10, 4, 4, 0.1f);
    CheckTrue("a small object over a far-plane sky is 0, not the far plane",
              NearestInvW(Grid(0.0011f), full) == 0.f);

    // Layout: a row pitch wider than the grid, and a smaller grid.
    static float padded[kDepthGridHeight * 80];
    for (int i = 0; i < kDepthGridHeight * 80; ++i) padded[i] = (i % 80) < kDepthGridWidth ? 0.1f : 77.f;
    CheckClose("row padding is not read",
               NearestInvW(MakeDepthGrid(padded, kDepthGridWidth, kDepthGridHeight, 80, 0.f), full, full, 0.f), 0.1,
               0.1, 1e-6);
    float small[16 * 9];
    for (int i = 0; i < 16 * 9; ++i) small[i] = 0.1f;
    small[4 * 16 + 8] = 0.7f;
    CheckClose("a 16 x 9 grid", NearestInvW(MakeDepthGrid(small, 16, 9, 16, 0.f), full, full, 0.f), 0.7, 0.7, 1e-6);
    CheckTrue("no cells", NearestInvW(MakeDepthGrid(nullptr, 64, 36, 64, 0.f), full) == kNoDepthSample);
    CheckTrue("a grid larger than the scratch", NearestInvW(MakeDepthGrid(g_grid, 128, 72, 128, 0.f), full) ==
                                                kNoDepthSample);
    CheckTrue("a pitch narrower than a row", NearestInvW(MakeDepthGrid(g_grid, 64, 36, 32, 0.f), full) ==
                                             kNoDepthSample);
    Fill(0.1f);
    CheckTrue("a NaN region", NearestInvW(Grid(), full, MakeFrameRect((float)kNaN, 0.f, 1.f, 1.f)) == kNoDepthSample);
    CheckTrue("an inverted region", NearestInvW(Grid(), full, MakeFrameRect(0.6f, 0.f, 0.4f, 1.f)) == kNoDepthSample);
    Block(31, 17, 1, 1, 0.9f);
    CheckClose("a region narrower than a cell takes the cell under it",
               NearestInvW(Grid(), full, MakeFrameRect(0.49f, 0.48f, 0.495f, 0.485f)), 0.9, 0.9, 1e-6);
}

static void TestAim()
{
    printf("aim\n");
    const FrameRect full = FullFrame();
    Fill(0.1f);
    CheckClose("uniform", AimInvW(Grid(), full), 0.1, 0.1, 1e-6);
    // The 2 x 2 patch at the centre is cells 31..32 x 17..18.
    Block(31, 17, 2, 2, 0.4f);
    CheckClose("the centre patch", AimInvW(Grid(), full), 0.4, 0.4, 1e-6);
    Fill(0.1f);
    Block(30, 17, 1, 2, 0.4f);
    Block(33, 17, 1, 2, 0.4f);
    Block(31, 16, 2, 1, 0.4f);
    Block(31, 19, 2, 1, 0.4f);
    CheckClose("cells around the patch are not read", AimInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.1f);
    Block(32, 18, 1, 1, 50.f);
    CheckClose("one hot cell in the patch is rejected", AimInvW(Grid(), full), 0.1, 0.1, 1e-6);
    Fill(0.f);
    Block(31, 17, 2, 1, 0.3f);   // half the patch on an object, half sky
    CheckClose("on an object's edge, the object", AimInvW(Grid(), full), 0.3, 0.3, 1e-6);
    Fill(0.f);
    Block(31, 17, 1, 1, 0.3f);   // one cell of four
    CheckTrue("mostly sky is no sample", AimInvW(Grid(), full) == kNoDepthSample);
    Fill(0.f);
    CheckTrue("sky is no sample", AimInvW(Grid(), full) == kNoDepthSample);
    Fill((float)kNaN);
    CheckTrue("NaN is no sample", AimInvW(Grid(), full) == kNoDepthSample);
    Block(31, 17, 1, 1, 0.3f);
    CheckClose("NaN cells are ignored", AimInvW(Grid(), full), 0.3, 0.3, 1e-6);
    Fill(0.001f);
    CheckTrue("a far-plane sky is no sample", AimInvW(Grid(0.0011f), full) == kNoDepthSample);

    // The aim point is laid out on the displayed frame.
    Fill(0.1f);
    Block(15, 17, 2, 2, 0.6f);   // grid x 0.25
    CheckClose("the centre of a displayed left half", AimInvW(Grid(), MakeFrameRect(0.f, 0.f, 0.5f, 1.f)), 0.6, 0.6,
               1e-6);
    CheckClose("an aim point off centre", AimInvW(Grid(), full, 0.f, 0.25f, 0.5f), 0.6, 0.6, 1e-6);
    CheckClose("an offset in grid widths", AimInvW(Grid(), full, -0.25f), 0.6, 0.6, 1e-6);
    Fill(0.1f);
    Block(0, 0, 2, 2, 0.6f);
    CheckClose("a patch is kept inside the grid", AimInvW(Grid(), full, -2.f, 0.f, 0.f), 0.6, 0.6, 1e-6);
    Fill(0.1f);
    Block(28, 15, 8, 6, 0.2f);
    CheckClose("a larger patch", AimInvW(Grid(), full, 0.f, 0.5f, 0.5f, 8, 6), 0.2, 0.2, 1e-6);
    Block(32, 18, 1, 1, 0.9f);
    CheckClose("a 1 x 1 patch is the cell right of and below the centre", AimInvW(Grid(), full, 0.f, 0.5f, 0.5f, 1, 1),
               0.9, 0.9, 1e-6);
}

// The left eye's depth buffer, in symmetric mode, holds what lies at the centre view's x at x + EyeSampleOffset.
static void TestEyeCorrection()
{
    printf("per-eye sampling correction\n");
    const float s = 0.1f, c = 10.f;
    float eL, eR;
    EyeSeparations(s, EyeSymmetric, eL, eR);
    const float background = 0.002f, object = 0.01f;   // 500 and 100 units: both behind the screen plane
    // Render the left eye: an object spanning [0.48, 0.52] of the centre view, displaced by its own disparity, on a
    // background displaced by its own (uniform, so it does not matter where it lands).
    Fill(background);
    const float shiftObj = 0.5f * NdcShift(eL, c, object);
    for (int x = 0; x < kDepthGridWidth; ++x)
    {
        const float cx0 = (float)x / kDepthGridWidth, cx1 = (float)(x + 1) / kDepthGridWidth;
        if (cx1 > 0.48f + shiftObj && cx0 < 0.52f + shiftObj) Block(x, 12, 1, 12, object);
    }
    CheckTrue("uncorrected, the left eye's centre shows the background", AimInvW(Grid(), FullFrame()) == background);
    const float off = EyeSampleOffset(eL, c, object);
    CheckClose("the offset is the eye's half NDC shift", off, 0.5 * (double)eL * (1.0 - (double)c * object), 0.05,
               1e-5);
    CheckClose("corrected, the object", AimInvW(Grid(), FullFrame(), off), object, object, 1e-6);
    CheckTrue("the game's own camera needs none", EyeSampleOffset(0.f, c, object) == 0.f);
    CheckClose("no estimate is taken as infinity", EyeSampleOffset(eL, c, kNoDepthSample), 0.5 * eL, 0.05, 1e-6);
    CheckTrue("on the screen plane there is none", fabsf(EyeSampleOffset(eL, c, 1.f / c)) < 1e-7f);
    CheckTrue("the right eye's offset is opposite", EyeSampleOffset(eR, c, object) == -off);
}

// The correlator's disparity, right minus left, is the difference of the eyes' NDC shifts in pixels.
static void TestDisparity()
{
    printf("correlator fallback\n");
    const float seps[] = { 0.02f, 0.05f, 0.12f, -0.05f };
    const float convs[] = { 0.5f, 10.f, 250.f };
    const float widths[] = { 512.f, 960.f, 1920.f };
    const double depths[] = { 0.3, 0.9, 1.0, 1.7, 6.0, 80.0, 1e6 };   // multiples of the convergence
    for (int mode = 0; mode < 3; ++mode) for (float s : seps) for (float c : convs) for (float W : widths)
        for (double k : depths)
        {
            float eL, eR;
            EyeSeparations(s, (EyeMode)mode, eL, eR);
            const double invW = 1.0 / (k * c);
            const double D = ((double)eR - eL) * (1.0 - c * invW) * W * 0.5;
            CheckClose("the model's disparity", D, (double)s * W * (1.0 - c * invW), fabs(s) * W, 1e-6);
            const double scale = (1.0 + c * invW) / c;
            CheckClose("right minus left inverts", InvWFromDisparity((float)D, DisparityRightMinusLeft, s, c, W), invW,
                       scale, 2e-6);
            CheckClose("left minus right inverts", InvWFromDisparity((float)-D, DisparityLeftMinusRight, s, c, W), invW,
                       scale, 2e-6);
        }
    CheckClose("zero disparity is the screen plane", InvWFromDisparity(0.f, DisparityRightMinusLeft, 0.05f, 8.f, 1920.f),
               0.125, 0.125, 1e-6);
    CheckTrue("the background's disparity is infinity",
              InvWFromDisparity(96.f, DisparityRightMinusLeft, 0.05f, 8.f, 1920.f) == 0.f);
    CheckTrue("past the background is still infinity",
              InvWFromDisparity(130.f, DisparityRightMinusLeft, 0.05f, 8.f, 1920.f) == 0.f);
    CheckTrue("the sign matters", InvWFromDisparity(-96.f, DisparityRightMinusLeft, 0.05f, 8.f, 1920.f) > 0.2f);
    CheckTrue("zero separation", InvWFromDisparity(10.f, DisparityRightMinusLeft, 0.f, 8.f, 1920.f) == kNoDepthSample);
    CheckTrue("zero convergence", InvWFromDisparity(10.f, DisparityRightMinusLeft, 0.05f, 0.f, 1920.f) ==
                                  kNoDepthSample);
    CheckTrue("zero width", InvWFromDisparity(10.f, DisparityRightMinusLeft, 0.05f, 8.f, 0.f) == kNoDepthSample);
    CheckTrue("NaN disparity", InvWFromDisparity((float)kNaN, DisparityRightMinusLeft, 0.05f, 8.f, 1920.f) ==
                               kNoDepthSample);
}

int main()
{
    TestTiming();
    TestDepthMap();
    TestDx9ShaderOnly();
    TestSelection();
    TestNearest();
    TestAim();
    TestEyeCorrection();
    TestDisparity();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

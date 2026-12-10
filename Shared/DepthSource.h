/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The depth of what is on screen, for auto-convergence, autofocus and the crosshair. Everything after the readback
// works in inverse distance invW = 1/w, in the unit the convergence is in (world units, or near-plane multiples on
// DX9's shader-only path; nothing here cares which): disparity is linear in it (NdcShift), sky is 0, and "nearest" is
// a plain maximum whichever way a game's depth buffer runs. Pure math, no allocation. See
// docs\stereo_controls_migration_plan.md, "Depth readback".
//
//   DepthMap           stored depth -> invW: a straight line for any perspective projection
//   DepthGrid          the read-back grid: per cell, the largest invW (nearest thing) in the left eye's depth buffer
//   NearestInvW        a high percentile of invW over a region of the displayed frame (auto-convergence)
//   AimInvW            the median of a small patch at the aim point (crosshair, autofocus)
//   InvWFromDisparity  the colour correlator's result as an invW, the fallback when there is no depth buffer
//
// A depth sample is a float: finite and >= 0 is an invW, kNoDepthSample (negative) is none. 0 means "at infinity".

#pragma once

#include <math.h>
#include <string.h>

#include "StereoControls.h"

namespace wiz3d {
namespace stereo {

// ---------------------------------------------------------------------------------------------------------------
// Helpers with names windows.h's min and max macros leave alone. Finiteness is read from the bits, which /fp:fast
// cannot optimise away the way it can x != x.

inline bool StereoIsFinite(float x)
{
    unsigned u;
    memcpy(&u, &x, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

inline float StereoMinF(float a, float b) { return a < b ? a : b; }
inline float StereoMaxF(float a, float b) { return a > b ? a : b; }
inline float StereoClampF(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

const float kNoDepthSample = -1.f;

inline bool IsDepthSample(float invW) { return StereoIsFinite(invW) && invW >= 0.f; }

// ---------------------------------------------------------------------------------------------------------------
// Frame timing. The loops' rates are per-frame values at 60 Hz, converted to the frame's own delta so a game at 30 or
// at 500 fps follows the same wall-clock trajectory.

const float kFrameDtDefault = 1.f / 60.f;   // a delta that is unknown, zero or negative
const float kFrameDtMax     = 0.25f;        // a hitch longer than this counts as this: one sample never replaces all

inline float SanitizeDt(float dtSeconds)
{
    if (!StereoIsFinite(dtSeconds) || !(dtSeconds > 0.f)) return kFrameDtDefault;
    return StereoMinF(dtSeconds, kFrameDtMax);
}

// The fraction of the gap an EMA closes in dtSeconds, given the fraction it closes per frame at 60 Hz.
inline float RateForDt(float rate60, float dtSeconds)
{
    if (!(rate60 > 0.f)) return 0.f;
    if (rate60 >= 1.f) return 1.f;
    return 1.f - powf(1.f - rate60, dtSeconds * 60.f);
}

// ---------------------------------------------------------------------------------------------------------------
// Stored depth to inverse distance: invW = a + b * stored. For any perspective projection the depth after the divide
// is depth = m22 + m23 / w (m22 the depth at infinity, m23 what scales with 1/w), so invW is linear in it, and the
// viewport's depth range is one more straight line on top.

struct DepthMap
{
    float a;
    float b;
};

inline float DepthToInvW(const DepthMap& m, float stored)
{
    return m.a + m.b * stored;
}

// From the projection's z row in the form depth = m22 + m23 / w, w being the view depth (stereo::SceneZRow and
// ZRowOf give it in this form). Standard, reversed and infinite-far projections alike: standard m22 = f/(f-n),
// m23 = -nf/(f-n); reversed m22 = -n/(f-n), m23 = nf/(f-n); infinite m22 = 1, m23 = -n; reversed infinite m22 = 0,
// m23 = n. The result maps depth after the divide; compose with the viewport (DepthMapWithDepthRange) for stored depth.
inline bool DepthMapFromZRow(float m22, float m23, DepthMap& out)
{
    if (!StereoIsFinite(m22) || !StereoIsFinite(m23) || m23 == 0.f) return false;
    out.a = -m22 / m23;
    out.b = 1.f / m23;
    return StereoIsFinite(out.a) && StereoIsFinite(out.b);
}

// DX9's shader-only path: the injected code shifts by e * (1 - C * (1 - depth / Q)) (Dx9ShaderOnlyNdcShift), which
// is NdcShift with invW = 1 - depth / Q. That invW is in multiples of the game's near plane, the unit C is in there,
// and it needs neither the game's projection nor its near plane. Q is the synthetic projection's _33.
inline DepthMap Dx9ShaderOnlyDepthMap(float syntheticQ)
{
    DepthMap m;
    m.a = 1.f;
    m.b = -1.f / syntheticQ;
    return m;
}

// Undo the viewport: stored = minZ + depth * (maxZ - minZ) (D3D9 MinZ/MaxZ, D3D10+ MinDepth/MaxDepth, Vulkan
// minDepth/maxDepth, which may be inverted). The GPU reduction can then take the final a and b.
inline bool DepthMapWithDepthRange(const DepthMap& ofDepth, float minZ, float maxZ, DepthMap& out)
{
    const float range = maxZ - minZ;
    if (!StereoIsFinite(range) || range == 0.f) return false;
    out.b = ofDepth.b / range;
    out.a = ofDepth.a - ofDepth.b * minZ / range;
    return StereoIsFinite(out.a) && StereoIsFinite(out.b);
}

// The invW at or below which a cell is sky: the map at the buffer's clear depth, with a margin for the GPU's rounding.
// 0 for an infinite projection; 1/far for a finite one, where cleared pixels would otherwise read as the far plane.
inline float SkyInvW(const DepthMap& m, float clearDepth)
{
    const float v = DepthToInvW(m, clearDepth);
    return StereoIsFinite(v) && v > 0.f ? v * 1.001f : 0.f;
}

// The invW of the projection's near plane, from a map already composed with the viewport's depth range [minZ, maxZ]
// (DepthMapWithDepthRange with the same minZ and maxZ): the larger of the map's values at the range's two ends, so
// standard, reversed and inverted ranges alike. 1/near for a game projection; 1 on DX9's shader-only path (invW is in
// near-plane multiples there). 0 when it is not finite or not positive (no usable map).
inline float NearPlaneInvW(const DepthMap& composed, float minZ, float maxZ)
{
    const float v = StereoMaxF(DepthToInvW(composed, minZ), DepthToInvW(composed, maxZ));
    return StereoIsFinite(v) && v > 0.f ? v : 0.f;
}

// ---------------------------------------------------------------------------------------------------------------
// The read-back grid. The GPU reduces the LEFT eye's depth buffer to kDepthGridWidth x kDepthGridHeight cells, each
// the largest invW in that cell (the nearest thing; 0 where the cell is all sky), over the whole render target. The
// grid is read back one to three frames late.

const int kDepthGridWidth    = 64;
const int kDepthGridHeight   = 36;
const int kDepthGridMaxCells = kDepthGridWidth * kDepthGridHeight;   // the statistics' scratch; larger is refused

struct DepthGrid
{
    const float* cells;   // row 0 is the top of the image
    int   width;
    int   height;
    int   rowPitch;       // floats from one row to the next, >= width
    float skyInvW;        // a cell at or below this is sky (SkyInvW); non-finite cells are ignored
};

inline DepthGrid MakeDepthGrid(const float* cells, int width, int height, int rowPitch, float skyInvW)
{
    DepthGrid g;
    g.cells = cells; g.width = width; g.height = height; g.rowPitch = rowPitch;
    g.skyInvW = StereoIsFinite(skyInvW) ? StereoMaxF(skyInvW, 0.f) : 0.f;
    return g;
}

// A rectangle as fractions, left/top 0 to right/bottom 1.
struct FrameRect
{
    float x0, y0, x1, y1;
};

inline FrameRect MakeFrameRect(float x0, float y0, float x1, float y1)
{
    FrameRect r;
    r.x0 = x0; r.y0 = y0; r.x1 = x1; r.y1 = y1;
    return r;
}

// The part of the grid the viewer sees: all of it, unless a compositor crops (an ultrawide eye cut to 16:9). The
// statistics are laid out on the displayed frame, so scenery outside it can never win "nearest".
inline FrameRect FullFrame() { return MakeFrameRect(0.f, 0.f, 1.f, 1.f); }

// "Nearest" ignores the frame's edges, where HUD-hugging geometry and the player's own body sit: the middle 85% x 90%.
const float kNearestRoiWidth  = 0.85f;
const float kNearestRoiHeight = 0.90f;
// About the 2nd percentile of distance: one hot cell (a particle, a muzzle flash, a sliver at the edge) is rejected,
// an object covering a few percent of the region is not.
const float kNearestPercentile = 0.02f;
// The aim patch, in cells: 2 x 2 straddles the centre of an even grid, about 3% of the width on a side.
const int kAimPatchCells = 2;

inline FrameRect NearestRoi()
{
    return MakeFrameRect(0.5f - 0.5f * kNearestRoiWidth, 0.5f - 0.5f * kNearestRoiHeight,
                         0.5f + 0.5f * kNearestRoiWidth, 0.5f + 0.5f * kNearestRoiHeight);
}

namespace detail {

inline bool GridUsable(const DepthGrid& g)
{
    return g.cells && g.width > 0 && g.height > 0 && g.rowPitch >= g.width &&
           g.width * g.height <= kDepthGridMaxCells;
}

// The cells [i0, i1) of n whose centres lie in [f0, f1), f in fractions of the grid; at least the one nearest the
// middle when the span is narrower than a cell. False when the span is unusable.
inline bool CellSpan(float f0, float f1, int n, int& i0, int& i1)
{
    if (!StereoIsFinite(f0) || !StereoIsFinite(f1)) return false;
    f0 = StereoClampF(f0, 0.f, 1.f);
    f1 = StereoClampF(f1, 0.f, 1.f);
    if (f1 < f0) return false;
    const float fn = (float)n;
    i0 = (int)ceilf(f0 * fn - 0.5f);
    i1 = (int)ceilf(f1 * fn - 0.5f);
    if (i0 < 0) i0 = 0;
    if (i1 > n) i1 = n;
    if (i1 <= i0)
    {
        int c = (int)floorf(0.5f * (f0 + f1) * fn);
        if (c < 0) c = 0;
        if (c > n - 1) c = n - 1;
        i0 = c;
        i1 = c + 1;
    }
    return true;
}

inline float Mid3(float x, float y, float z)
{
    return x > y ? (y > z ? y : (x > z ? z : x)) : (x > z ? x : (y > z ? z : y));
}

// The k-th largest (k from 0) of a[0, n), all finite; reorders a. Quickselect with a median-of-three pivot.
inline float KthLargest(float* a, int n, int k)
{
    int lo = 0, hi = n - 1;
    while (lo < hi)
    {
        const float p = Mid3(a[lo], a[lo + (hi - lo) / 2], a[hi]);
        int i = lo, j = hi;
        while (i <= j)
        {
            while (a[i] > p) ++i;
            while (a[j] < p) --j;
            if (i <= j)
            {
                const float t = a[i]; a[i] = a[j]; a[j] = t;
                ++i; --j;
            }
        }
        // [lo, j] >= p >= [i, hi], and everything strictly between j and i equals p.
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return a[k];
    }
    return a[k];
}

}   // namespace detail

// The nearest significant thing in a region of the displayed frame: the invW that a `percentile` fraction of the
// region's cells exceed, sky counting as 0. 0 ("nothing near", which lets auto-convergence relax to the manual value)
// when fewer cells than that are nearer than the sky, all-sky included; kNoDepthSample (no information this frame)
// only when the region holds no finite cell at all.
inline float NearestInvW(const DepthGrid& g, const FrameRect& displayed, const FrameRect& roi,
                         float percentile = kNearestPercentile)
{
    if (!detail::GridUsable(g)) return kNoDepthSample;
    const float dw = displayed.x1 - displayed.x0, dh = displayed.y1 - displayed.y0;
    int x0, x1, y0, y1;
    if (!detail::CellSpan(displayed.x0 + roi.x0 * dw, displayed.x0 + roi.x1 * dw, g.width, x0, x1) ||
        !detail::CellSpan(displayed.y0 + roi.y0 * dh, displayed.y0 + roi.y1 * dh, g.height, y0, y1))
        return kNoDepthSample;

    float scratch[kDepthGridMaxCells];
    int finite = 0, above = 0;
    for (int y = y0; y < y1; ++y)
    {
        const float* row = g.cells + y * g.rowPitch;
        for (int x = x0; x < x1; ++x)
        {
            const float v = row[x];
            if (!StereoIsFinite(v)) continue;
            ++finite;
            if (v > g.skyInvW) scratch[above++] = v;
        }
    }
    if (finite == 0) return kNoDepthSample;
    const float p = StereoIsFinite(percentile) ? StereoClampF(percentile, 0.f, 1.f) : kNearestPercentile;
    int k = (int)((float)finite * p);
    if (k > finite - 1) k = finite - 1;
    if (k >= above) return 0.f;   // the rank falls among the sky cells (all of them sky included)
    return detail::KthLargest(scratch, above, k);
}

inline float NearestInvW(const DepthGrid& g, const FrameRect& displayed)
{
    return NearestInvW(g, displayed, NearestRoi(), kNearestPercentile);
}

// What lies under the aim point: the median of a patchW x patchH patch of cells centred on (aimX, aimY), fractions of
// the displayed frame, moved by offsetX in fractions of the grid's width (EyeSampleOffset). With an even count the
// nearer of the middle two, so a crosshair on an object's edge stays on the object. Sky is no data: kNoDepthSample
// when the median is sky or the patch has no finite cell, else a positive invW.
inline float AimInvW(const DepthGrid& g, const FrameRect& displayed, float offsetX = 0.f, float aimX = 0.5f,
                     float aimY = 0.5f, int patchW = kAimPatchCells, int patchH = kAimPatchCells)
{
    if (!detail::GridUsable(g)) return kNoDepthSample;
    const float gx = displayed.x0 + aimX * (displayed.x1 - displayed.x0) + offsetX;
    const float gy = displayed.y0 + aimY * (displayed.y1 - displayed.y0);
    if (!StereoIsFinite(gx) || !StereoIsFinite(gy)) return kNoDepthSample;
    if (patchW < 1) patchW = 1;
    if (patchH < 1) patchH = 1;
    if (patchW > g.width) patchW = g.width;
    if (patchH > g.height) patchH = g.height;
    int x0 = (int)floorf(gx * (float)g.width - 0.5f * (float)patchW + 0.5f);
    int y0 = (int)floorf(gy * (float)g.height - 0.5f * (float)patchH + 0.5f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x0 > g.width - patchW) x0 = g.width - patchW;
    if (y0 > g.height - patchH) y0 = g.height - patchH;

    float scratch[kDepthGridMaxCells];
    int n = 0;
    for (int y = y0; y < y0 + patchH; ++y)
    {
        const float* row = g.cells + y * g.rowPitch;
        for (int x = x0; x < x0 + patchW; ++x)
        {
            const float v = row[x];
            if (!StereoIsFinite(v)) continue;
            scratch[n++] = v > g.skyInvW ? v : 0.f;
        }
    }
    if (n == 0) return kNoDepthSample;
    const float m = detail::KthLargest(scratch, n, (n - 1) / 2);
    return m > 0.f ? m : kNoDepthSample;
}

// ---------------------------------------------------------------------------------------------------------------
// A per-eye depth buffer has no centre view: everything in it is displaced by its own disparity. What lies at an
// undisplaced position x (where the crosshair is placed, and the game's camera ray) is found at x + this offset in the
// sampled eye's buffer, in fractions of that buffer's (and the grid's) width. It depends on the depth being measured,
// so pass the previous estimate (the aim smoother's value); it settles in a frame or two. 0 for the eye that is the
// game's own camera (e == 0), which is the left eye in right-only mode.
inline float EyeSampleOffset(float eSampledEye, float convergence, float invWEstimate)
{
    const float invW = IsDepthSample(invWEstimate) ? invWEstimate : 0.f;
    return 0.5f * NdcShift(eSampledEye, convergence, invW);
}

// ---------------------------------------------------------------------------------------------------------------
// The colour correlator (ShiftFinder) measures d, the horizontal offset in pixels between the eyes' images of the
// centre strip. Right minus left is s * W * (1 - c * invW) for eye images W pixels wide in every eye mode (the eyes'
// e differ by 2s), so invW = (1 - D / (s * W)) / c. W is the width of the images the correlator compared.

enum DisparitySign
{
    DisparityRightMinusLeft =  1,   // d is the right eye's image position minus the left's
    DisparityLeftMinusRight = -1,
};

// Centre depth from the correlator. 0 for a disparity at or beyond the background's (infinity, or noise past it);
// kNoDepthSample when separation or convergence is 0, the width is not positive or the input is not finite.
inline float InvWFromDisparity(float disparityPx, DisparitySign sign, float separation, float convergence,
                               float eyeWidth)
{
    if (!StereoIsFinite(disparityPx) || !StereoIsFinite(separation) || !StereoIsFinite(convergence) ||
        separation == 0.f || convergence == 0.f || !(eyeWidth > 0.f))
        return kNoDepthSample;
    const float rightMinusLeft = sign == DisparityLeftMinusRight ? -disparityPx : disparityPx;
    const float invW = (1.f - rightMinusLeft / (separation * eyeWidth)) / convergence;
    if (!StereoIsFinite(invW)) return kNoDepthSample;
    return invW > 0.f ? invW : 0.f;
}

}   // namespace stereo
}   // namespace wiz3d

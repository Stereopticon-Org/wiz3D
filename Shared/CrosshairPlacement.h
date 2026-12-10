/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Where the laser sight, and any overlay shifted to a scene depth, goes in each eye. The sight is drawn into each eye's
// image before composition at the disparity the world has at the aim depth, so it is right in every output mode.
// Pure math, no allocation. See docs\stereo_controls_migration_plan.md, "Crosshair".
//
//   AimDepthState      the aim depth, smoothed: dead band and EMA, the last valid value held through sky and
//                      dropouts, the screen plane until the first sample
//   CrosshairPixelOffset   per-eye offset from the undisplaced position, from that eye's e
//   ClampOverlayShift  the asymmetric safety clamp: wider in front of the screen than behind it

#pragma once

#include <math.h>

#include "StereoControls.h"
#include "DepthSource.h"

namespace wiz3d {
namespace stereo {

// The aim-depth EMA, in invW, per frame at 60 Hz, and its relative dead band (a change smaller than 1% does not
// move the sight).
const float kAimRate60   = 0.25f;
const float kAimDeadBand = 0.01f;

// Overlay clamp limits, per eye, as fractions of the eye image's width, in an eye mode where both eyes move. Behind
// the screen the limit is physical: uncrossed disparity past the viewer's eye separation cannot be fused, and 0.05 per
// eye is about IPD / screen width for the pair. In front the eyes converge and nothing diverges, so the limit only
// guards against a bad sample flinging the overlay off screen.
const float kOverlayLimitNear   = 0.15f;
const float kOverlayLimitBehind = 0.05f;

struct AimDepthState
{
    float invW;        // valid when have
    bool  have;
    float pendingDt;   // time since the last sample, carried to the next

    AimDepthState() { Reset(); }

    void Reset()
    {
        invW = 0.f;
        have = false;
        pendingDt = 0.f;
    }
};

// The invW to place the sight at: the smoothed aim depth, or the screen plane (1 / convergence, no vergence change
// at all) until there has been a sample.
inline float AimDepthInvW(const AimDepthState& st, float convergence)
{
    if (st.have) return st.invW;
    return StereoIsFinite(convergence) && convergence > 0.f ? 1.f / convergence : 0.f;
}

// One frame: aimInvW is AimInvW, or the correlator's InvWFromDisparity. Sky, 0 and kNoDepthSample are no data, not
// infinity: the sight stays on the last thing it touched instead of jumping by the full separation to the background
// and back. Returns AimDepthInvW.
inline float UpdateAimDepth(AimDepthState& st, float aimInvW, float convergence, float dtSeconds)
{
    const float dt = SanitizeDt(dtSeconds);
    if (StereoIsFinite(aimInvW) && aimInvW > 0.f)
    {
        const float sampleDt = StereoMinF(st.pendingDt + dt, kFrameDtMax);
        st.pendingDt = 0.f;
        if (!st.have)
        {
            st.invW = aimInvW;
            st.have = true;
        }
        else
        {
            const float diff = aimInvW - st.invW;
            if (fabsf(diff) > kAimDeadBand * st.invW) st.invW += diff * RateForDt(kAimRate60, sampleDt);
        }
    }
    else
    {
        st.pendingDt = StereoMinF(st.pendingDt + dt, kFrameDtMax);
    }
    return AimDepthInvW(st, convergence);
}

// The sight's horizontal offset from the undisplaced position in one eye, in pixels of an eye image eyeWidth wide:
// the shift a world point at invW gets in that eye, e * (1 - c * invW) * W / 2. Zero on the screen plane.
inline float CrosshairPixelOffset(float e, float convergence, float invW, float eyeWidth)
{
    return NdcShift(e, convergence, invW) * eyeWidth * 0.5f;
}

// The clamp for a shift of an overlay at invW. Which limit applies depends on whether the overlay is in front of the
// screen plane, c * invW > 1 (the sign of invW - 1/c for a positive convergence; never in front for a non-positive
// one). Not on the sign of the shift: that encodes the eye and the sign of e, and flips between eyes while
// near-versus-far does not.
inline float ClampOverlayShift(float shiftPx, float eyeWidth, float convergence, float invW,
                               float limitNear = kOverlayLimitNear, float limitBehind = kOverlayLimitBehind)
{
    const bool inFront = convergence * invW > 1.f;
    const float lim = (inFront ? limitNear : limitBehind) * fabsf(eyeWidth);
    return StereoClampF(shiftPx, -lim, lim);
}

// The limits above are per eye with both eyes moving. In a one-eye mode the moving eye carries the pair's whole
// disparity, so its limits are doubled to keep the pair's limits the same in every mode (the still eye's shift is 0).
inline float OverlayLimitScale(EyeMode mode)
{
    return mode == EyeSymmetric ? 1.f : 2.f;
}

// CrosshairPixelOffset with the default limits, scaled for the eye mode.
inline float ClampedOverlayOffset(float e, float convergence, float invW, float eyeWidth, EyeMode mode)
{
    const float k = OverlayLimitScale(mode);
    return ClampOverlayShift(CrosshairPixelOffset(e, convergence, invW, eyeWidth), eyeWidth, convergence, invW,
                             k * kOverlayLimitNear, k * kOverlayLimitBehind);
}

}   // namespace stereo
}   // namespace wiz3d

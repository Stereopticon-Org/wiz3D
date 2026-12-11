/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The two depth-assist loops, each a state struct and an update called once per presented frame. Pure math: no
// globals, no I/O, no allocation. Both take depth as inverse distance (DepthSource.h) in the unit the convergence is
// in, and both return the convergence to render with; neither writes the preset. See
// docs\stereo_controls_migration_plan.md, "Auto-convergence" and "Autofocus".
//
//   auto-convergence  keeps the nearest significant object's pop-out within a budget by pulling convergence in. The
//                     manual convergence is the ceiling: it only ever pulls closer.
//   autofocus         holds the object under the aim point at the depth it had when the mode was switched on, by
//                     keeping convergence * invW_aim constant. It moves both ways; the manual value is where it
//                     starts, not a ceiling.
//
// Rates are per-frame values at 60 Hz converted with each frame's delta (RateForDt). The readback is one to three
// frames late and need not arrive every frame: pass kNoDepthSample on a frame without a new one, and the time is
// carried to the next sample.

#pragma once

#include <math.h>

#include "StereoControls.h"
#include "DepthSource.h"

namespace wiz3d {
namespace stereo {

// ---------------------------------------------------------------------------------------------------------------
// Auto-convergence.

// Allowed pop-out of the nearest object, per eye, as a fraction of the eye image's width (Alt+Num +/-).
const float kAutoConvBudgetDefault = 0.025f;

// The nearest-depth EMA, in invW. Fast toward the camera (comfort), slow away (convergence that chases every small
// recession reads as swimming). The dead band is relative: a fixed one is too twitchy up close and too slow far away.
const float kAutoConvNearRate60 = 0.20f;
const float kAutoConvFarRate60  = 0.05f;
const float kAutoConvDeadBand   = 0.005f;

// The 1/convergence smoother: prompt when pulling in, unhurried when easing back out.
const float kAutoConvPullRate60    = 0.14f;
const float kAutoConvRelaxRate60   = 0.06f;

// The temporal median ahead of the EMA rejects single-frame spikes the spatial percentile lets through. It spans a
// fixed time, five samples at 60 Hz, so its latency is the same at any frame rate, and never fewer than three
// samples, so the first sample after a dropout (which ages everything else out of the window) is not trusted alone.
const float kAutoConvMedianSeconds    = 4.5f / 60.f;
const int   kAutoConvMedianMinSamples = 3;
const int   kAutoConvHistoryMax       = 32;   // the window's samples above 430 fps

// Camera cuts. The raw sample (not the median, which needs half its window to cross a step) is tested against the
// EMA as a ratio, raw > 2.5 * ema, which reads the same in distance and in invW; a relative difference is bounded by 1
// one way (approach in distance, recession in invW) and a large threshold on it is silently one-sided. Only an
// approach snaps; a recession eases, or anything moving close to the camera thrashes in and out. A cut must
// persist from its first sample to a later one at least a 60 Hz frame apart (two samples at 60 Hz or less, five at
// 240), and snaps to the median of its last three samples.
const float kAutoConvCutRatio       = 2.5f;
const float kAutoConvCutSeconds     = 1.f / 60.f;
const int   kAutoConvCutSnapSamples = 3;

// The floor both loops take as minConvergence: convergence may not come nearer than this many times the projection's
// near plane, whatever unit the game's distances are in.
const float kConvergenceNearPlaneFloor = 2.f;

// The floor from the near plane's invW (NearPlaneInvW): kConvergenceNearPlaneFloor / nearPlaneInvW, in the unit the
// convergence is in (2 on DX9's shader-only path, where the near plane is 1). 0, no floor, when the near plane is
// unknown (not finite or not positive).
inline float ConvergenceFloorFromNearPlane(float nearPlaneInvW)
{
    if (!StereoIsFinite(nearPlaneInvW) || !(nearPlaneInvW > 0.f)) return 0.f;
    const float floorC = kConvergenceNearPlaneFloor / nearPlaneInvW;
    return StereoIsFinite(floorC) ? floorC : 0.f;
}

struct AutoConvergenceState
{
    float history[kAutoConvHistoryMax];     // raw samples, a ring; historyHead is the next slot
    float historyDt[kAutoConvHistoryMax];   // the time from the sample before to each one
    int   historyCount;
    int   historyHead;
    float nearInvW;                         // the EMA of the nearest invW; valid when haveNear
    bool  haveNear;
    float invConvergence;                   // the smoother; valid when haveConvergence
    bool  haveConvergence;
    float cutRun[kAutoConvCutSnapSamples];  // the latest samples of a cut being confirmed, oldest first
    int   cutRunCount;                      // consecutive samples past the cut ratio
    float cutRunSeconds;                    // time from the first of them to the latest
    float pendingDt;                        // time since the last sample, carried to the next
    float target;                           // this frame's target convergence (telemetry)
    int   snapCount;                        // cuts snapped since the last reset (telemetry)

    AutoConvergenceState() { Reset(); }

    void Reset()
    {
        for (int i = 0; i < kAutoConvHistoryMax; ++i) { history[i] = 0.f; historyDt[i] = 0.f; }
        for (int i = 0; i < kAutoConvCutSnapSamples; ++i) cutRun[i] = 0.f;
        historyCount = 0; historyHead = 0;
        nearInvW = 0.f; haveNear = false;
        invConvergence = 0.f; haveConvergence = false;
        cutRunCount = 0; cutRunSeconds = 0.f;
        pendingDt = 0.f;
        target = 0.f;
        snapCount = 0;
    }
};

namespace detail {

inline void PushHistory(AutoConvergenceState& st, float v, float dt)
{
    st.history[st.historyHead] = v;
    st.historyDt[st.historyHead] = dt;
    st.historyHead = (st.historyHead + 1) % kAutoConvHistoryMax;
    if (st.historyCount < kAutoConvHistoryMax) ++st.historyCount;
}

// The median of the samples younger than kAutoConvMedianSeconds, and of at least the kAutoConvMedianMinSamples
// newest. With an even count the farther of the middle two: the prefilter is there to hold back spikes toward the
// camera.
inline float HistoryMedian(const AutoConvergenceState& st)
{
    float window[kAutoConvHistoryMax];
    int n = 0;
    float age = 0.f;
    int idx = st.historyHead;
    for (int i = 0; i < st.historyCount; ++i)
    {
        idx = (idx + kAutoConvHistoryMax - 1) % kAutoConvHistoryMax;
        if (i >= kAutoConvMedianMinSamples && age >= kAutoConvMedianSeconds) break;
        window[n++] = st.history[idx];
        age += st.historyDt[idx];
    }
    return KthLargest(window, n, n / 2);
}

inline float CutRunMedian(const AutoConvergenceState& st)
{
    float v[kAutoConvCutSnapSamples];
    const int n = st.cutRunCount < kAutoConvCutSnapSamples ? st.cutRunCount : kAutoConvCutSnapSamples;
    for (int i = 0; i < n; ++i) v[i] = st.cutRun[i];
    return KthLargest(v, n, n / 2);
}

inline void PushCutRun(AutoConvergenceState& st, float v)
{
    if (st.cutRunCount < kAutoConvCutSnapSamples) st.cutRun[st.cutRunCount] = v;
    else
    {
        for (int i = 1; i < kAutoConvCutSnapSamples; ++i) st.cutRun[i - 1] = st.cutRun[i];
        st.cutRun[kAutoConvCutSnapSamples - 1] = v;
    }
    ++st.cutRunCount;
}

}   // namespace detail

// One frame of auto-convergence; returns the convergence to render with.
//
//   enabled            the mode is selected. Off, or separation <= 0, or manualConvergence <= 0 (negative presets):
//                      the state is reset and manualConvergence returned, so switching it off snaps straight back.
//   separation         the canonical s (not a per-eye e).
//   budget             kAutoConvBudgetDefault, or the game's setting; 0 puts the nearest object on the screen plane.
//   minConvergence     the closest it may pull in (ConvergenceFloorFromNearPlane), 0 for none. A floor above
//                      manualConvergence leaves manual.
//   nearestInvW        NearestInvW, or the correlator's InvWFromDisparity; 0 is "nothing near", kNoDepthSample is no
//                      sample this frame (the last value is held).
//
// The target puts the nearest object's pop-out, (s/2) * (c * invW - 1), exactly at the budget:
// c = (1 + 2 * budget / s) / invW, capped at the manual value.
inline float UpdateAutoConvergence(AutoConvergenceState& st, bool enabled, float separation, float manualConvergence,
                                   float budget, float minConvergence, float nearestInvW, float dtSeconds)
{
    if (!enabled || !StereoIsFinite(separation) || !StereoIsFinite(manualConvergence) || !(separation > 0.f) ||
        !(manualConvergence > 0.f))
    {
        st.Reset();
        st.target = manualConvergence;
        return manualConvergence;
    }
    const float dt = SanitizeDt(dtSeconds);
    if (!StereoIsFinite(budget) || !(budget > 0.f)) budget = 0.f;
    // c * invW of an object whose pop-out is exactly the budget.
    const float atBudget = 1.f + 2.f * budget / separation;

    bool snapped = false;
    if (IsDepthSample(nearestInvW))
    {
        const float sampleDt = StereoMinF(st.pendingDt + dt, kFrameDtMax);
        st.pendingDt = 0.f;
        if (!st.haveNear)
        {
            st.nearInvW = nearestInvW;
            st.haveNear = true;
            detail::PushHistory(st, nearestInvW, 0.f);
        }
        else
        {
            if (nearestInvW > kAutoConvCutRatio * st.nearInvW)
            {
                if (st.cutRunCount > 0) st.cutRunSeconds += sampleDt;
                detail::PushCutRun(st, nearestInvW);
                if (st.cutRunSeconds >= kAutoConvCutSeconds * 0.999f)
                {
                    const float v = detail::CutRunMedian(st);
                    st.nearInvW = v;
                    st.historyCount = 0;
                    st.historyHead = 0;
                    detail::PushHistory(st, v, 0.f);
                    st.cutRunCount = 0;
                    st.cutRunSeconds = 0.f;
                    ++st.snapCount;
                    snapped = true;
                }
            }
            else
            {
                st.cutRunCount = 0;
                st.cutRunSeconds = 0.f;
            }
            if (!snapped)
            {
                detail::PushHistory(st, nearestInvW, sampleDt);
                const float m = detail::HistoryMedian(st);
                const float diff = m - st.nearInvW;
                if (fabsf(diff) > kAutoConvDeadBand * st.nearInvW)
                {
                    // A larger invW is nearer.
                    const float rate = diff > 0.f ? kAutoConvNearRate60 : kAutoConvFarRate60;
                    st.nearInvW += diff * RateForDt(rate, sampleDt);
                }
            }
        }
    }
    else
    {
        st.pendingDt = StereoMinF(st.pendingDt + dt, kFrameDtMax);
    }

    float target = manualConvergence;
    if (st.haveNear && manualConvergence * st.nearInvW > atBudget) target = atBudget / st.nearInvW;
    if (StereoIsFinite(minConvergence) && target < minConvergence) target = minConvergence;
    if (target > manualConvergence) target = manualConvergence;
    st.target = target;

    // Smoothed in 1/convergence, where disparity is linear: a lerp of convergence itself lunges as it gets small.
    const float invTarget = 1.f / target;
    const float invManual = 1.f / manualConvergence;
    if (!st.haveConvergence)
    {
        st.invConvergence = invManual;
        st.haveConvergence = true;
    }
    if (st.invConvergence < invManual) st.invConvergence = invManual;   // the manual value moved in under it
    if (snapped) st.invConvergence = invTarget;
    else
    {
        // A larger reciprocal is a nearer convergence: the direction to hurry.
        const float rate = invTarget > st.invConvergence ? kAutoConvPullRate60 : kAutoConvRelaxRate60;
        st.invConvergence += (invTarget - st.invConvergence) * RateForDt(rate, dt);
    }
    return StereoMinF(1.f / st.invConvergence, manualConvergence);
}

// ---------------------------------------------------------------------------------------------------------------
// Autofocus.

// followSpeed is the legacy ShiftSpeed: 90% of a change is followed in 2 / (1 + followSpeed) seconds, 1 s at the
// default. The floor is ConvergenceFloorFromNearPlane, as for auto-convergence (0 for none).
const float kAutofocusFollowSpeedDefault = 1.f;
// Relative dead band on 1/convergence: aim-depth jitter below it does not move the whole picture.
const float kAutofocusDeadBand = 0.005f;

struct AutofocusState
{
    float ratio;            // convergence * invW_aim to hold; valid when haveRatio
    bool  haveRatio;
    float recordedManual;   // the manual convergence the ratio was recorded from
    float invConvergence;   // the smoother; valid when haveConvergence
    bool  haveConvergence;
    float target;           // the latest target convergence, held while there is no sample

    AutofocusState() { Reset(); }

    void Reset()
    {
        ratio = 0.f; haveRatio = false;
        recordedManual = 0.f;
        invConvergence = 0.f; haveConvergence = false;
        target = 0.f;
    }
};

// The 1/convergence fraction autofocus follows in dtSeconds.
inline float AutofocusRateForDt(float followSpeed, float dtSeconds)
{
    const float speed = StereoIsFinite(followSpeed) ? StereoMaxF(followSpeed, 0.f) : kAutofocusFollowSpeedDefault;
    const float t90 = 2.f / (1.f + speed);
    return 1.f - powf(0.1f, dtSeconds / t90);
}

// One frame of autofocus; returns the convergence to render with.
//
//   enabled, separation, manualConvergence  as UpdateAutoConvergence: off or not positive resets and returns manual.
//   manualChanged      the user changed the manual convergence this frame: the ratio is recorded again, from the
//                      new value and the current aim. A manual value other than the recorded one does the same.
//   aimInvW            AimInvW (raw; this loop smooths), or the correlator's InvWFromDisparity. Not positive or
//                      kNoDepthSample: no sample, the last target is held. Before the first sample after a
//                      (re)record, the manual value is returned.
//   followSpeed        kAutofocusFollowSpeedDefault, or the legacy ShiftSpeed.
//   minConvergence     the closest it may come (ConvergenceFloorFromNearPlane), 0 for none. A manual value closer
//                      than that is the floor instead: it may move out from manual, never further in.
inline float UpdateAutofocus(AutofocusState& st, bool enabled, float separation, float manualConvergence,
                             bool manualChanged, float aimInvW, float followSpeed, float minConvergence,
                             float dtSeconds)
{
    if (!enabled || !StereoIsFinite(separation) || !StereoIsFinite(manualConvergence) || !(separation > 0.f) ||
        !(manualConvergence > 0.f))
    {
        st.Reset();
        st.target = manualConvergence;
        return manualConvergence;
    }
    const float dt = SanitizeDt(dtSeconds);
    const bool sample = StereoIsFinite(aimInvW) && aimInvW > 0.f;

    if (!st.haveRatio || manualChanged || manualConvergence != st.recordedManual)
    {
        st.recordedManual = manualConvergence;
        st.invConvergence = 1.f / manualConvergence;
        st.haveConvergence = true;
        st.target = manualConvergence;
        st.haveRatio = sample;
        if (sample) st.ratio = manualConvergence * aimInvW;
        return manualConvergence;
    }

    float floorC = StereoIsFinite(minConvergence) && minConvergence > 0.f ? minConvergence : 0.f;
    if (floorC > manualConvergence) floorC = manualConvergence;
    if (sample) st.target = StereoMaxF(st.ratio / aimInvW, floorC);
    else st.target = StereoMaxF(st.target, floorC);

    const float invTarget = 1.f / st.target;
    const float gap = invTarget - st.invConvergence;
    if (fabsf(gap) > kAutofocusDeadBand * st.invConvergence)
        st.invConvergence += gap * AutofocusRateForDt(followSpeed, dt);
    return StereoMaxF(1.f / st.invConvergence, floorC);
}

}   // namespace stereo
}   // namespace wiz3d

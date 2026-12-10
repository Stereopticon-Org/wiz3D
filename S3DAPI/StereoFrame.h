/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The stereo state every backend renders from, read once per frame or per draw, and the helpers the backends share for
// it: the depth-assist result, the NvAPI bridge's units and steps, and the OSD status line. The math is in
// Shared\StereoControls.h; this is the part that needs gInfo. Included by GlobalData.h.

#pragma once

#include "GlobalData.h"
#include "..\Shared\StereoControls.h"

namespace wiz3d {
namespace stereo {

// What a backend renders with this frame.
struct StereoFrame
{
	float separation;					// the game's separation (DataInput::Separation), negative while the active preset's
										// convergence is: the one place that sign is applied
	float convergenceManual;			// the active preset's convergence, as stored
	float convergence;					// what to render with: the published depth-assist convergence when there is one and
										// the mode is not off (AssistConvergence: auto-convergence never above the manual
										// value), else the manual one
	float eyeSepLeft, eyeSepRight;		// per-eye clip separation e for the requested eye mode; 0 while stereo is off
	float budget;						// the auto-convergence budget
	int   depthAssist;					// DepthAssistMode of the active preset
	bool  active;						// gInfo.Input.StereoActive
	bool  swapEyes;						// gInfo.Input.SwapEyes. e is not swapped for it: the backends swap the eye images.
};

// No lock and no allocation, so it can be called per draw. The fields are read without the hotkey lock; each is a
// single aligned value, so a hotkey press lands between two snapshots at worst.
S3DAPI_API StereoFrame Snapshot(EyeMode mode);

// The depth-assist loop's output (auto-convergence or autofocus, whichever the active preset selects). In memory only:
// never saved, never written into the preset. A value that is not positive or not finite clears it, and so does a
// change of the active preset's DepthAssist mode or of the sign of its convergence. A preset switch, Ctrl+F5 and a
// profile reload keep it: the backend's loop carries on across them, and clearing it would render one frame at the
// manual value before the loop publishes again. Ignored while the active preset's DepthAssist is off.
S3DAPI_API void  PublishAssistConvergence(float convergence);
// What Snapshot renders with for the published value, 0 when there is none: nothing published, DepthAssist off, or a
// convergence that is not positive (depth assist is off for it). Auto-convergence: never above the active preset's
// convergence, its ceiling (AssistedConvergence). Autofocus: 0 while the active preset's convergence differs from the
// one the value was published under, as the loop then records its ratio again and returns that convergence.
S3DAPI_API float AssistConvergence();

// The hotkeys' steps, also used by the NvAPI bridge. dir > 0 increases. ramp is the key-repeat acceleration (1 for a
// single step), applied the way the hotkeys always have.
// Separation (the game's magnitude): KEY_STEP_SEPARATION, clamped to 0..MAX_SEPARATION.
inline float StepSeparation(float separation, int dir, float ramp = 1.f)
{
	const float magnitude = fabsf(separation);
	float stepped = magnitude + (dir > 0 ? 1.f : -1.f) * (KEY_STEP_SEPARATION * ramp + magnitude * (ramp - 1.f));
	if (stepped < 0.f) stepped = 0.f;
	if (stepped > MAX_SEPARATION) stepped = MAX_SEPARATION;
	return stepped;
}

// Convergence: multiplied or divided by KEY_FACTOR_CONVERGENCE, magnitude clamped to MIN_CONVERGENCE..MAX_CONVERGENCE,
// sign kept.
inline float StepConvergence(float convergence, int dir, float ramp = 1.f)
{
	const float factor = 1.f + (KEY_FACTOR_CONVERGENCE - 1.f) * ramp;
	float magnitude = fabsf(convergence);
	magnitude = dir > 0 ? magnitude * factor : magnitude / factor;
	if (!(magnitude >= MIN_CONVERGENCE)) magnitude = MIN_CONVERGENCE;
	if (magnitude > MAX_CONVERGENCE) magnitude = MAX_CONVERGENCE;
	return convergence < 0.f ? -magnitude : magnitude;
}

// Auto-convergence budget: KEY_STEP_AUTOCONVERGENCE_BUDGET, clamped to MIN..MAX_AUTOCONVERGENCE_BUDGET.
inline float StepBudget(float budget, int dir, float ramp = 1.f)
{
	float stepped = budget + (dir > 0 ? 1.f : -1.f) * KEY_STEP_AUTOCONVERGENCE_BUDGET * ramp;
	if (!(stepped >= MIN_AUTOCONVERGENCE_BUDGET)) stepped = MIN_AUTOCONVERGENCE_BUDGET;
	if (stepped > MAX_AUTOCONVERGENCE_BUDGET) stepped = MAX_AUTOCONVERGENCE_BUDGET;
	return stepped;
}

// A convergence preset's load-time default from preset 0's convergence (the base): half of it for preset 1, double
// for preset 2. The magnitude is halved or doubled and clamped to MIN_CONVERGENCE..MAX_CONVERGENCE; the sign is kept.
inline float DerivedPresetConvergence(float base, int index)
{
	if (index <= 0)
		return base;
	float magnitude = fabsf(base) * (index == 1 ? 0.5f : 2.f);
	if (!(magnitude >= MIN_CONVERGENCE)) magnitude = MIN_CONVERGENCE;
	if (magnitude > MAX_CONVERGENCE) magnitude = MAX_CONVERGENCE;
	return base < 0.f ? -magnitude : magnitude;
}

// ---------------------------------------------------------------------------------------------------------------
// The NvAPI bridge, with NVIDIA's semantics. Each takes the hotkey lock and changes the game's separation or the active
// preset's convergence in gInfo.Input; none saves (the backends' deferred WriteInputData picks the change up). They know
// nothing of whether a wrapper is alive yet: a bridge that answers with defaults before that keeps doing so itself.

// NvAPI_Stereo_GetEyeSeparation: NVIDIA's driver reports a fixed eye separation, 6.4 cm.
const float kNvEyeSeparation = 0.064f;

S3DAPI_API bool  NvIsActivated();
S3DAPI_API void  NvSetActivated(bool active);
// Separation in NVIDIA's percent: the game's separation (a magnitude) / kNvEyeSeparation * 100. Setting clamps the
// separation to 0..MAX_SEPARATION (so up to about 390%, past NVIDIA's 100).
S3DAPI_API float NvGetSeparationPercent();
S3DAPI_API void  NvSetSeparationPercent(float percent);
// Convergence as NVIDIA's positive distance: the manual value's magnitude, not the depth-assist one. Setting ignores a
// value that is not finite, takes its magnitude clamped to MIN_CONVERGENCE..MAX_CONVERGENCE, and keeps the active
// preset's sign (a negative preset stays negative, so the separation's sign rule is not flipped).
S3DAPI_API float NvGetConvergence();
S3DAPI_API void  NvSetConvergence(float convergence);
// One hotkey step, without the key-repeat ramp.
S3DAPI_API void  NvStepSeparation(int dir);
S3DAPI_API void  NvStepConvergence(int dir);

// ---------------------------------------------------------------------------------------------------------------
// The OSD status line, the same for every renderer, e.g. with sep " | ":
//   Preset 2 | Sep 5.0% | Conv 12.5 (auto 8.30, budget 2.5%)
//   Preset 2 | Sep 5.0% | Conv 12.5 (focus 9.10)
//   Preset 2 | Sep 5.0% | Conv 12.5 (auto, budget 2.5%)		auto-convergence on, nothing published yet
//   Preset 2 | Sep 5.0% | Conv 12.5 | Eyes Swapped			depth assist off
// Separation in percent of the screen width; convergences to three significant digits, so every hotkey step shows.
S3DAPI_API void FormatOsdStatus(char* buf, size_t n, const char* sep = " | ");
S3DAPI_API void FormatOsdStatusW(wchar_t* buf, size_t n, const wchar_t* sep = L" | ");

}	// namespace stereo
}	// namespace wiz3d

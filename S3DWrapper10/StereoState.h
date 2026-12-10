/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The stereo state the DX10/DX11 wrapper renders with: the clip-space pair of Shared\StereoControls.h, read once per
// frame. Left is the game's camera; the right eye's clip separation e and the convergence c shift every right draw by
// x_clip += e * (w - c), with no projection scale. A camera position, where one is needed, is t = e * c / p00 along
// the camera's right axis, with p00 the scene camera's (SceneP00); a site that has none this frame skips its
// world-space edit, and the forward shift still applies.

#pragma once

#include <float.h>
#include "..\S3DAPI\GlobalData.h"   // StereoFrame.h, StereoControls.h
#include "..\Shared\CrosshairPlacement.h"

namespace wiz3d
{
namespace stereo
{

// Retakes the frame's snapshot (S3DAPI Snapshot, right eye only). Called at each backend's frame boundary: the end of
// Context11Proxy::EndFrame, and the start of the DX10 right-eye replay. Before the first call, the first read takes it.
void        BeginFrame();
StereoFrame Frame();
// The right eye's clip separation e this frame: gInfo.COMWrapEyeShift when that developer override is non-zero, else
// the snapshot's; 0 while stereo is off.
float       EyeSep();
// The frame's convergence c: the depth-assist result when there is one, else the active preset's.
float       Convergence();

// A per-shader ConvergenceShift: that shader's convergence is 1 / (1/c + shift), its separation unchanged. A shift
// that takes 1/c + shift to zero or past it (or within 1/MAX_CONVERGENCE of zero) puts the plane as far out as a
// convergence goes: MAX_CONVERGENCE on c's side, as DX9 does (CBaseStereoRenderer::GetShaderConvergenceDelta). A zero c
// is left as it is.
inline float ShaderConvergence(float c, float shift)
{
    if (shift == 0.f || c == 0.f) return c;
    const float sum = 1.f / c + shift;
    if (sum * c > 0.f && fabsf(sum) * MAX_CONVERGENCE > 1.f) return 1.f / sum;
    return c < 0.f ? -MAX_CONVERGENCE : MAX_CONVERGENCE;
}

// The forward shift as a patch of a 4x4 matrix (16 floats, a row per register; transposed = a column per register):
// column 0 += e * the w-producing column, then _41 -= e * c.
inline void ShiftMatrix(float* f, bool transposed, float e, float c)
{
    const float m41 = -e * c;
    if (transposed) { f[0] += e * f[12]; f[1] += e * f[13]; f[2] += e * f[14]; f[3] += e * f[15] + m41; }
    else            { f[0] += e * f[3];  f[4] += e * f[7];  f[8] += e * f[11]; f[12] += e * f[15] + m41; }
}

// The overlay clamp (ClampOverlayShift, its limits scaled for this right-only backend by OverlayLimitScale) as bounds
// on an overlay's NDC shift b * (1 - c * invW), for the shaders that clamp it as a linear function of stored depth. In
// front of the screen (c * invW > 1) that shift has the sign of -b and behind it the sign of b, whatever c and invW, so
// the near limit bounds the -b side and the behind limit the b side: clamp(shift, lo, hi) is ClampOverlayShift exactly
// (Dx11StereoPathTest), with no branch on depth.
inline void OverlayShiftBounds(float b, float& lo, float& hi)
{
    const float ndc = 2.f * OverlayLimitScale(EyeRightOnly);   // eye-width fraction -> NDC
    const float nearLim = ndc * kOverlayLimitNear, behindLim = ndc * kOverlayLimitBehind;
    if (b < 0.f) { lo = -behindLim; hi = nearLim; }
    else         { lo = -nearLim;   hi = behindLim; }
}

// The same bounds for a depth-tested sprite in the scene (ClipSpaceSprites: particles, flares, sky sprites), which must
// stay on the geometry around it: only the near side keeps the overlay's eye-width limit; behind the screen the bound is
// the shift at infinity, b itself, so a sprite at any depth up to infinity (or put there for want of a depth) keeps its
// exact shift whatever the separation, and only a depth past infinity (c * invW < 0) is held at infinity's.
inline void SceneSpriteShiftBounds(float b, float& lo, float& hi)
{
    const float nearLim = 2.f * OverlayLimitScale(EyeRightOnly) * kOverlayLimitNear;
    if (b < 0.f) { lo = b;        hi = nearLim; }
    else         { lo = -nearLim; hi = b; }
}

// The scene camera's p00, the one source every camera offset reads: the one a profile feature published (StereoTexture's
// TanX, RightCamera's most-moved camera) this frame or the previous one, else the previous frame's most frequent clean
// camera matrix (the vote). 0 = unknown.
float SceneP00();
// The p00 the camera-matrix tests compare a matrix's focal with (the scene z row's, CameraFamily, the view and viewport
// matrices', OtherViewFocal): the vote first, so a feature's camera (a weapon's or a capture's block may be the one moved
// most) never decides which matrices are the scene's; the fresh published one where nothing votes. 0 = unknown.
float CameraTestP00();
void  PublishCameraP00(float p00);
// t = e * c / SceneP00(): the right camera's offset along its right axis for that eye separation and convergence.
// false (t = 0) when no scene camera is known.
bool  SceneCameraOffset(float e, float c, float& t);

// Under UiProjectionParallax SceneNear: a camera of this p00 is not the gameplay camera (its focal is beyond 2x from it).
bool  OtherViewFocal(float p00);
bool  SceneZRow(float& m22, float& m23);   // the scene projection's z row (z_ndc = m22 + m23 / w); false = none this frame

}   // namespace stereo
}   // namespace wiz3d

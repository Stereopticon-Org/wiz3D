/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The stereo controls every backend shares: a clip-space separation and a convergence distance, in the convention of
// NVIDIA 3D Vision and 3Dmigoto (x_clip += separation * (w - convergence)). Pure math, no dependencies, so the
// standalone proof in TestsPack\StereoControlsTest includes it as is. See docs\stereo_controls_migration_plan.md.
//
//   separation   total disparity of a point at infinity, as a fraction of the screen width. It depends on neither
//                the convergence nor the game's field of view.
//   convergence  distance of the zero-parallax plane, in the unit the shift is computed in: clip-space w wherever
//                the projection is known, multiples of the game's near plane on DX9's shader-only path (Dx9ShaderOnly*).

#pragma once

#include <math.h>

namespace wiz3d {
namespace stereo {

struct Controls
{
    float separation;
    float convergence;
};

// Which eye carries the shift. The values are gInfo.SeparationMode's.
enum EyeMode
{
    EyeSymmetric = 0,   // both eyes move, half each
    EyeRightOnly = 1,   // the left eye is the game's own camera
    EyeLeftOnly  = 2,   // the right eye is the game's own camera
};

// Per-eye clip separation e: the right eye's minus the left eye's is 2 * separation in every mode.
inline void EyeSeparations(float separation, EyeMode mode, float& eLeft, float& eRight)
{
    switch (mode)
    {
    case EyeRightOnly: eLeft = 0.f;                 eRight = 2.f * separation; break;
    case EyeLeftOnly:  eLeft = -2.f * separation;   eRight = 0.f;              break;
    default:           eLeft = -separation;         eRight = separation;       break;
    }
}

// The forward model, in clip space: x_clip += ForwardShift.
inline float ForwardShift(float e, float convergence, float w)
{
    return e * (w - convergence);
}

// The same shift after the perspective divide, from the inverse distance 1/w. Linear in 1/w, and 1/w is linear in the
// stored depth of any perspective projection, so this is linear in stored depth too.
inline float NdcShift(float e, float convergence, float invW)
{
    return e * (1.f - convergence * invW);
}

// Pixel shift of an overlay at depth z in an eye image eyeWidth pixels wide. A depth that is not positive is treated
// as infinity, which is where an unknown depth does the least harm (it cannot pop out).
inline float PixelShift(float e, float convergence, float z, float eyeWidth)
{
    const float invW = z > 0.f ? 1.f / z : 0.f;
    return NdcShift(e, convergence, invW) * eyeWidth * 0.5f;
}

// View-space position of that eye's camera along camera right, for the sites that need a camera and not a shift
// (right-eye camera constants, inverse matrices, ray reconstruction). p00 is the projection's x scale.
inline float CameraOffset(float e, float convergence, float p00)
{
    return e * convergence / p00;
}

// ---------------------------------------------------------------------------------------------------------------
// DX9. The driver adds A * row 1 to row 3 and B * row 1 to row 4 of a "driver projection" DP, and hands the vertex
// shader DP^-1 * that. dp11 and dp34 are DP's _11 (x scale, negative for a mirrored game) and _34 (+1 left-handed,
// -1 right-handed).
//
//   DP is the game's projection        x += e * (w - C), C in clip w
//   DP is the driver's synthetic one   x += e * (w - C * (w - z / Q)), Q the synthetic _33 (1 to seven digits):
//                                      C counts the game's near plane, see Dx9ShaderOnlyNdcShift
inline void Dx9AB(float e, float convergence, float dp11, float dp34, float& A, float& B)
{
    A = e * dp34 / dp11;
    B = -e * convergence / dp11;
}

// The shader-only path's shift after the divide, from the clip-space depth z/w (stored depth with the viewport's
// depth range undone). Exact for any game projection: no near plane, far plane or field of view enters.
inline float Dx9ShaderOnlyNdcShift(float e, float convergence, float zOverW, float syntheticQ)
{
    return e * (1.f - convergence * (1.f - zOverW / syntheticQ));
}

// ---------------------------------------------------------------------------------------------------------------
// Legacy presets (StereoBase, One_div_ZPS). A zero One_div_ZPS has no equivalent pair (the old shift is then a
// constant offset with no zero-parallax plane) and the conversions return false.

// The live conversion: the pair that reproduces the old picture at this projection. xScale is the scale the old math
// multiplied by: the projection's _11 on DX10/DX11 and DX9, the camera's (or VKSeparationScale) on Vulkan. Signs are
// kept, so a negative One_div_ZPS gives a negative separation and a negative convergence.
inline bool FromLegacy(float stereoBase, float oneDivZps, float separationScale, float xScale, Controls& out)
{
    if (oneDivZps == 0.f) return false;
    out.separation  = stereoBase * oneDivZps * separationScale * xScale * 0.5f;
    out.convergence = 1.f / oneDivZps;
    return true;
}

// DX9 divided the convergence term by the viewport's MaxZ (BaseStereoRenderer_Main.cpp, "scale"), and flipped the
// camera shift for a mirrored projection, so the magnitude of dp11 is what scaled the separation.
inline bool FromLegacyDx9(float stereoBase, float oneDivZps, float dp11, float viewportMaxZ, Controls& out)
{
    if (!FromLegacy(stereoBase, oneDivZps, 1.f, fabsf(dp11), out)) return false;
    if (viewportMaxZ > 0.01f) out.convergence /= viewportMaxZ;
    return true;
}

// The static conversion for stored presets: the convergence carries over exactly, 1 / One_div_ZPS with its sign, or
// One_div_ZPS squared where the injected DX9 code squared it (VertexShaderModificationMethod 2). The separation does
// not carry over (it depended on the field of view the preset was tuned at).
inline bool ConvergenceFromLegacy(float oneDivZps, bool squared, float& convergence)
{
    if (oneDivZps == 0.f) return false;
    convergence = squared ? oneDivZps * oneDivZps : 1.f / oneDivZps;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Depth assist publishes a convergence for the frames after the one it was computed in, so the manual (preset) value a
// frame renders with may have moved since. The convergence to render from a published one:
//
//   manual not positive (depth assist is off for a negative preset), or nothing published (not positive): manual.
//   capAtManual (auto-convergence, whose ceiling the manual value is): the published value, but never above manual.
//                A value published before the manual value came in under it renders as manual, which is what the
//                loop returns next.
//   otherwise (autofocus, for which manual is a starting point): the published value.
inline float AssistedConvergence(float manualConvergence, float published, bool capAtManual)
{
    if (!(manualConvergence > 0.f) || !(published > 0.f) || !(published <= 3.402823466e+38f)) return manualConvergence;
    return capAtManual && published > manualConvergence ? manualConvergence : published;
}

}   // namespace stereo
}   // namespace wiz3d

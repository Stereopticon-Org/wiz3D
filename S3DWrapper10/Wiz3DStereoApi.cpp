/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*
* Mirror of S3DWrapper9/Wiz3DStereoApi.cpp. The DX11 wrapper reads and
* writes the same gInfo.Input the DX9 wrapper does, through the shared
* NvAPI helpers (wiz3d::stereo::Nv*, S3DAPI StereoFrame.h); the only
* difference is the renderer-presence sentinel type (Device11Proxy instead
* of CBaseStereoRenderer).
*/

#include "StdAfx.h"
#include "Wiz3DStereoApi.h"
#include "Device11Proxy.h"
#include "..\S3DAPI\GlobalData.h"

// Renderer-presence sentinel. See the DX9 counterpart for why we don't
// mutate the renderer's state directly: wiz3D reads from gInfo.Input every
// frame, so writes have to land there. This pointer just tells us the
// wrapper is alive enough to honour state changes; before that, NvApi
// callers see static defaults so they don't bail out early (HelixMod and
// 3D Vision Auto Mode games are unforgiving about this). The helpers take
// the hotkey lock; a change is saved by the wrapper's deferred
// WriteInputData like a hotkey's.
static wiz3d::Device11Proxy* g_pActiveRenderer = nullptr;

extern "C"
{

void Wiz3D_RegisterActiveRenderer(wiz3d::Device11Proxy* pRenderer)
{
    g_pActiveRenderer = pRenderer;
}

void Wiz3D_UnregisterActiveRenderer(wiz3d::Device11Proxy* pRenderer)
{
    if (g_pActiveRenderer == pRenderer)
        g_pActiveRenderer = nullptr;
}

int Wiz3D_GetStereoActive()
{
    if (!g_pActiveRenderer)
        return 1;
    return wiz3d::stereo::NvIsActivated() ? 1 : 0;
}

void Wiz3D_SetStereoActive(int active)
{
    if (!g_pActiveRenderer)
        return;  // wrapper not alive yet; caller will retry once it is
    wiz3d::stereo::NvSetActivated(active != 0);
}

float Wiz3D_GetSeparationPercent()
{
    if (!g_pActiveRenderer)
        return 50.0f;
    return wiz3d::stereo::NvGetSeparationPercent();
}

void Wiz3D_SetSeparationPercent(float percent)
{
    if (!g_pActiveRenderer)
        return;
    wiz3d::stereo::NvSetSeparationPercent(percent);
}

float Wiz3D_GetConvergence()
{
    if (!g_pActiveRenderer)
        return 1.0f;
    return wiz3d::stereo::NvGetConvergence();
}

void Wiz3D_SetConvergence(float depth)
{
    if (!g_pActiveRenderer)
        return;
    if (depth <= 0.0f)
        return;
    wiz3d::stereo::NvSetConvergence(depth);
}

void Wiz3D_StepSeparation(int dir)
{
    if (!g_pActiveRenderer)
        return;
    wiz3d::stereo::NvStepSeparation(dir);
}

void Wiz3D_StepConvergence(int dir)
{
    // "Increase convergence" pushes the zero-parallax plane further away.
    if (!g_pActiveRenderer)
        return;
    wiz3d::stereo::NvStepConvergence(dir);
}

int Wiz3D_HasProfileEntry()
{
    // Reflects static load state from process startup; renderer registration
    // not required (profile flags are set during ReadProfilesAllParts well
    // before any Device creation).
    return (gInfo.bMatchedInBase || gInfo.bMatchedInCommunity || gInfo.bMatchedInUser) ? 1 : 0;
}

}  // extern "C"

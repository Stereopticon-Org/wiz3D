/*
* wiz3D laser-sight renderer -- DX9 StereoInjector variant.
*
* Mirror of S3DWrapper10/LaserSightRenderer.h. Replaces the dead
* S3DWrapper9/DX9LaserSight.cpp path which depends on the never-shipped
* %ALLUSERSPROFILE%\resources.zip asset (same iZ3D installer problem
* that killed the legacy OSD).
*
* Synthesises the crosshair sprite in-code and draws it as an alpha-blended
* D3DFVF_XYZRHW quad through the fixed-function pipeline. The caller
* (CBaseStereoRenderer::DrawLaserSight) places it in each eye's image before
* composition, at the shift the world has at the aim depth.
*/
#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d9.h>

namespace wiz3d
{

class LaserSightRenderer9
{
public:
    LaserSightRenderer9();
    ~LaserSightRenderer9();

    bool Init(IDirect3DDevice9* device);
    void ReleaseAll();
    void OnDeviceLost();   // drop DEFAULT-pool texture at game Reset()
    // One sprite centred at (centreX, centreY), pixels of the bound render target, snapped to the nearest pixel.
    void Render(IDirect3DDevice9* device, float centreX, float centreY);

private:
    bool BuildCrosshairTexture(IDirect3DDevice9* dev);
    void DrawQuad(IDirect3DDevice9* device, float x, float y, float w, float h);

    static const int kSpriteSize = 64;

    IDirect3DTexture9* m_tex        = nullptr;
    bool               m_initDone   = false;
    bool               m_initFailed = false;
};

}  // namespace wiz3d

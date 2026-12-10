/*
* wiz3D laser-sight sprite -- DX11 StereoInjector variant.
*
* The crosshair sprite the composite draws into each eye image, at the
* disparity the world has at the aim depth (SwapChain11Proxy::PlaceSight,
* DrawCompositePass), so every output mode carries it at that depth. Replaces
* the legacy S3DWrapper10/LaserSight.cpp (and S3DWrapper9/DX9LaserSight.cpp)
* path which depends on %ALLUSERSPROFILE%\resources.zip ->
* Driver/LaserSight.png -- an iZ3D-era InnoSetup installer asset that doesn't
* ship with the current wiz3D zip-release pipeline.
*
* Synthesises the crosshair sprite in-code (circle + 4 radial ticks + centre
* dot, black halo), uploaded once to a D3D11 texture.
*
* Gated by gInfo.Input.LaserSightEnable (Ctrl+Numpad / hotkey).
*/
#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>

namespace wiz3d
{

class LaserSightRenderer
{
public:
    static const int kSpriteSize = 64;  // 64x64 eye-image pixels

    LaserSightRenderer();
    ~LaserSightRenderer();

    bool Init(ID3D11Device* device);
    void ReleaseAll();

    // The sprite (BGRA, straight alpha) and its linear clamp sampler; null before Init succeeds.
    ID3D11ShaderResourceView* SpriteView() const { return m_initDone ? m_srv : nullptr; }
    ID3D11SamplerState*       Sampler() const    { return m_initDone ? m_sampler : nullptr; }

private:
    bool  BuildCrosshairTexture(ID3D11Device* dev);

    ID3D11Texture2D*          m_tex     = nullptr;
    ID3D11ShaderResourceView* m_srv     = nullptr;
    ID3D11SamplerState*       m_sampler = nullptr;

    bool                      m_initDone   = false;
    bool                      m_initFailed = false;
};

}  // namespace wiz3d

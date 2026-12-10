/*
* wiz3D DX11 laser-sight sprite -- see LaserSightRenderer.h.
*/
#include "StdAfx.h"
#include "LaserSightRenderer.h"
#include "..\S3DAPI\GlobalData.h"

#include <stdlib.h>
#include <vector>

namespace wiz3d
{

LaserSightRenderer::LaserSightRenderer() {}
LaserSightRenderer::~LaserSightRenderer() { ReleaseAll(); }

// Synthesise a 64x64 crosshair sprite into a BGRA DIB and upload once to
// a D3D11 texture. The pattern is a crisp 1px white circle with 4 radial
// ticks + a 1px centre dot; thin black outline halo for readability over
// bright backgrounds. All drawn with GDI geometric primitives so no
// external PNG asset is needed.
bool LaserSightRenderer::BuildCrosshairTexture(ID3D11Device* dev)
{
    // Build the DIB in BGRA with per-pixel alpha.
    const int W = kSpriteSize, H = kSpriteSize;
    std::vector<BYTE> pixels((size_t)W * H * 4, 0);  // transparent black

    const int cx = W / 2, cy = H / 2;
    const int rOuter = 22;    // outer circle radius
    const int rInner = 20;    // inner circle radius (= 2px ring)
    const int tickOuter = 28; // tip of each radial tick
    const int tickInner = 24; // base of each radial tick
    const int tickHalf  = 2;  // tick thickness / 2

    auto putPixel = [&](int x, int y, BYTE r, BYTE g, BYTE b, BYTE a) {
        if ((unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return;
        BYTE* p = pixels.data() + ((size_t)y * W + x) * 4;
        p[0] = b; p[1] = g; p[2] = r; p[3] = a;
    };

    // Black outline halo first (one pixel wider on every edge).
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int dx = x - cx, dy = y - cy;
            const int dSq = dx * dx + dy * dy;
            // Ring halo
            const int rH1 = (rOuter + 1), rH2 = (rInner - 1);
            if (dSq <= rH1 * rH1 && dSq >= rH2 * rH2)
                putPixel(x, y, 0, 0, 0, 220);
            // Radial tick halos (N/S/E/W, each one 2px wider than the stroke)
            const int ta = tickOuter + 1, tb = tickInner - 1, th = tickHalf + 1;
            if ((abs(dx) <= th && abs(dy) >= tb && abs(dy) <= ta) ||
                (abs(dy) <= th && abs(dx) >= tb && abs(dx) <= ta))
                putPixel(x, y, 0, 0, 0, 220);
            // Centre dot halo
            if (dSq <= 3 * 3) putPixel(x, y, 0, 0, 0, 220);
        }
    }
    // White foreground on top.
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int dx = x - cx, dy = y - cy;
            const int dSq = dx * dx + dy * dy;
            // Ring
            if (dSq <= rOuter * rOuter && dSq >= rInner * rInner)
                putPixel(x, y, 255, 255, 255, 255);
            // Radial ticks N/S/E/W
            if ((abs(dx) <= tickHalf && abs(dy) >= tickInner && abs(dy) <= tickOuter) ||
                (abs(dy) <= tickHalf && abs(dx) >= tickInner && abs(dx) <= tickOuter))
                putPixel(x, y, 255, 255, 255, 255);
            // Centre dot
            if (dSq <= 2 * 2) putPixel(x, y, 255, 255, 255, 255);
        }
    }

    D3D11_TEXTURE2D_DESC td = {};
    td.Width            = W;
    td.Height           = H;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_IMMUTABLE;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA sd = {};
    sd.pSysMem     = pixels.data();
    sd.SysMemPitch = (UINT)W * 4;
    HRESULT hr = dev->CreateTexture2D(&td, &sd, &m_tex);
    if (FAILED(hr) || !m_tex) return false;

    D3D11_SHADER_RESOURCE_VIEW_DESC sv = {};
    sv.Format              = td.Format;
    sv.ViewDimension       = D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    hr = dev->CreateShaderResourceView(m_tex, &sv, &m_srv);
    return SUCCEEDED(hr) && m_srv != nullptr;
}

bool LaserSightRenderer::Init(ID3D11Device* device)
{
    if (m_initDone)   return true;
    if (m_initFailed) return false;
    if (!device)      return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter   = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD   = D3D11_FLOAT32_MAX;
    if (FAILED(device->CreateSamplerState(&sd, &m_sampler)) || !BuildCrosshairTexture(device))
    {
        ReleaseAll();
        m_initFailed = true;
        return false;
    }
    m_initDone = true;
    return true;
}

void LaserSightRenderer::ReleaseAll()
{
    if (m_sampler) { m_sampler->Release(); m_sampler = nullptr; }
    if (m_srv)     { m_srv->Release();     m_srv     = nullptr; }
    if (m_tex)     { m_tex->Release();     m_tex     = nullptr; }
    m_initDone = false;
    m_initFailed = false;
}

}  // namespace wiz3d

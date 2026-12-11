/* wiz3D - DX11 analogue of ShiftFinder10 (AutoFocus / LaserSight image correlation)
 *
 * 0.4.1: the legacy DX10 ShiftFinder10 (AutoFocus.cpp/.h) ran on the DDI
 * interfaces (D3D10DDI_HRESOURCE / pfnResourceCopyRegion / pfnStagingResourceMap)
 * from the DDI-era wrapper path. Akshay's DX11 path (Context11Proxy /
 * Device11Proxy / SwapChain11Proxy) talks modern COM, so AutoFocus silently
 * dropped off the DX11 build.
 *
 * ShiftFinder11 keeps the shared S3DAPI ShiftFinder base (correlator, SSE
 * luminance converters, worker thread) and only re-implements the GPU staging
 * copy + CPU readback in DX11 COM. The strips go to a small ring of staging
 * textures and are read back with D3D11_MAP_FLAG_DO_NOT_WAIT once the GPU is
 * done with them, a frame or more later, so a kick never waits on the GPU.
 *
 * It is depth assist's fallback source (SwapChain11Proxy::DepthAssistFrame): the
 * centre strip's disparity, right image position minus left, in back-buffer pixels.
 *
 * One instance per SwapChain11Proxy (the staging size follows the BB dims).
 */

#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include "..\S3DAPI\ImageProcessing.h"

namespace wiz3d
{

// The format the correlator's staging copies of a back buffer in format f are made in: a copy stays within f's format
// family, so f itself when typed (sRGB included: the bytes are what is read) and its UNORM member when typeless.
// DXGI_FORMAT_UNKNOWN for a format the strip reader cannot convert (no copies are made then). ShiftFinderD3D10 too.
inline DXGI_FORMAT CorrelatorStagingFormat(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        return f;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

// Whether a staging format's bytes are B, G, R, X (else R, G, B, A); only for CorrelatorStagingFormat's results.
inline bool CorrelatorStagingIsBgr(DXGI_FORMAT f)
{
    return f != DXGI_FORMAT_R8G8B8A8_UNORM && f != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
}

class ShiftFinder11 : public ShiftFinder
{
public:
    ShiftFinder11();
    ~ShiftFinder11() { Clear(); }

    // dev / ctx are not AddRef'd; the SwapChain11Proxy owns them for the
    // staging texture's lifetime. leftRect / rightRect are the per-eye BB
    // rects to sample from (full BB usually); bbFormat the eye images' format
    // the staging ring is first made for (FindShift follows the source's).
    HRESULT Initialize(ID3D11Device* dev,
                       ID3D11DeviceContext* ctx,
                       const RECT* pLeftRect,
                       const RECT* pRightRect,
                       DXGI_FORMAT bbFormat);
    void    Clear();

    // Queues this frame's strips in a free staging slot (none free: this frame's are skipped), then, while the worker
    // is idle, hands it the newest strips the GPU has finished with. Never waits. The staging ring follows leftBB's
    // format; a format the reader cannot convert gets no copies.
    void    FindShift(ID3D11Texture2D* leftBB,
                      ID3D11Texture2D* rightBB,
                      UINT currentFrame);

    // The worker's kicks so far, and the currentFrame of the strips the last one correlates. Its result is complete
    // once IsCalculationComplete() is true after the kick (ShiftFinder::FindShift clears it before waking the worker).
    UINT    KickCount() const   { return m_kicks; }
    UINT    KickedFrame() const { return m_kickedFrame; }

protected:
    // The strips FindShift read back for the kick (true once per kick).
    virtual bool GetRTData() override;

private:
    // The staging ring for a source of this format: made anew when the format changes. S_OK = a ring, S_FALSE = the
    // format cannot be read (no ring), else the creation failed (no ring).
    HRESULT EnsureStaging(DXGI_FORMAT sourceFormat);
    void    ReleaseStaging();
    // One slot's strips into the correlator's buffers: 1 read, 0 the GPU is not done, -1 unusable (failure).
    int     ReadStrips(ID3D11Texture2D* staging);

    static const int  kRing   = 3;
    static const UINT kMaxAge = 4;   // frames a queued copy may wait for a kick
    struct Slot { ID3D11Texture2D* tex; UINT frame; bool pending; };

    ID3D11Device*         m_dev      = nullptr;
    ID3D11DeviceContext*  m_ctx      = nullptr;
    Slot                  m_ring[kRing] = {};   // each tex AddRef'd (released in Clear / ReleaseStaging)
    UINT                  m_stagingW = 0, m_stagingH = 0;
    DXGI_FORMAT           m_sourceFormat  = DXGI_FORMAT_UNKNOWN;   // the source format the ring was last made for
    DXGI_FORMAT           m_stagingFormat = DXGI_FORMAT_UNKNOWN;   // its CorrelatorStagingFormat
    bool                  m_haveStrips = false;
    UINT                  m_kicks = 0, m_kickedFrame = 0;

    // Source copy boxes derived from Initialize's RECTs.
    D3D11_BOX             m_srcBoxLeft  = {};
    D3D11_BOX             m_srcBoxRight = {};
};

} // namespace wiz3d

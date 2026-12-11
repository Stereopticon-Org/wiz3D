/* wiz3D - DX11 ShiftFinder implementation (see ShiftFinder11.h) */

#include "StdAfx.h"
#include "ShiftFinder11.h"
#include "AdapterFunctions.h"  // DDILog

#define INTERLACE_STEP (4)

namespace wiz3d
{

ShiftFinder11::ShiftFinder11()
{
}

void ShiftFinder11::Clear()
{
    // Stop the worker thread (base::Clear wakes it to stop and joins it) and
    // free the correlator buffers, then the staging ring.
    ShiftFinder::Clear();

    ReleaseStaging();
    m_haveStrips = false;
    m_dev      = nullptr;
    m_ctx      = nullptr;
    m_stagingW = m_stagingH = 0;
    m_sourceFormat = DXGI_FORMAT_UNKNOWN;
}

HRESULT ShiftFinder11::Initialize(ID3D11Device* dev,
                                  ID3D11DeviceContext* ctx,
                                  const RECT* pLeftRect,
                                  const RECT* pRightRect,
                                  DXGI_FORMAT bbFormat)
{
    if (m_bInitializationSuccessful) return S_OK;
    if (!dev || !ctx || !pLeftRect || !pRightRect) return E_INVALIDARG;

    // base::Initialize spins the worker thread + allocates the correlator
    // image buffers against the given RECTs. Needs non-const RECT* in the
    // base signature, so cast through -- base does not mutate.
    HRESULT hr = ShiftFinder::Initialize(const_cast<RECT*>(pLeftRect),
                                         const_cast<RECT*>(pRightRect));
    if (FAILED(hr) || !m_bInitializationSuccessful) return hr;

    m_dev      = dev;
    m_ctx      = ctx;

    // DX11 immediate context is single-threaded; the worker only runs the SSE
    // correlator over CPU-side buffers, never touches the context. Matches
    // the legacy DX10 toggle at AutoFocus.cpp:51.
    m_bDeviceIsMultithreaded = false;

    // Convert the base-class RECTs into DX11 copy boxes.
    m_srcBoxLeft.left   = (UINT)m_srcRectLeft.left;
    m_srcBoxLeft.top    = (UINT)m_srcRectLeft.top;
    m_srcBoxLeft.right  = (UINT)m_srcRectLeft.right;
    m_srcBoxLeft.bottom = (UINT)m_srcRectLeft.bottom;
    m_srcBoxLeft.front  = 0;
    m_srcBoxLeft.back   = 1;

    m_srcBoxRight.left   = (UINT)m_srcRectRight.left;
    m_srcBoxRight.top    = (UINT)m_srcRectRight.top;
    m_srcBoxRight.right  = (UINT)m_srcRectRight.right;
    m_srcBoxRight.bottom = (UINT)m_srcRectRight.bottom;
    m_srcBoxRight.front  = 0;
    m_srcBoxRight.back   = 1;

    m_stagingW = (UINT)m_SearchAreaSizeX;
    m_stagingH = (UINT)(2 * m_FrameSizeY * INTERLACE_STEP);
    m_sourceFormat = DXGI_FORMAT_UNKNOWN;
    hr = EnsureStaging(bbFormat);
    if (FAILED(hr))
    {
        m_bInitializationSuccessful = false;
        return hr;
    }
    return S_OK;
}

void ShiftFinder11::ReleaseStaging()
{
    for (Slot& s : m_ring)
    {
        if (s.tex) s.tex->Release();
        s = Slot();
    }
    m_stagingFormat = DXGI_FORMAT_UNKNOWN;
}

HRESULT ShiftFinder11::EnsureStaging(DXGI_FORMAT sourceFormat)
{
    if (sourceFormat == m_sourceFormat) return m_ring[0].tex ? S_OK : S_FALSE;
    ReleaseStaging();   // queued strips of the old format are dropped with it
    m_sourceFormat = sourceFormat;
    const DXGI_FORMAT format = CorrelatorStagingFormat(sourceFormat);
    if (format == DXGI_FORMAT_UNKNOWN)
    {
        DDILog("ShiftFinder11: eye images in format %d have no luminance converter; the correlator copies nothing\n",
               (int)sourceFormat);
        return S_FALSE;
    }
    if (!m_dev) return E_FAIL;

    D3D11_TEXTURE2D_DESC td = {};
    td.Width            = m_stagingW;
    td.Height           = m_stagingH;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = format;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_STAGING;
    td.BindFlags        = 0;
    td.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;
    td.MiscFlags        = 0;

    HRESULT hr = S_OK;
    for (Slot& s : m_ring)
        if (FAILED(hr = m_dev->CreateTexture2D(&td, nullptr, &s.tex))) break;
    if (FAILED(hr))
    {
        DDILog("ShiftFinder11: staging ring in format %d failed 0x%08lX; the correlator copies nothing\n", (int)format, hr);
        ReleaseStaging();
        return hr;
    }
    m_stagingFormat = format;
    return S_OK;
}

void ShiftFinder11::FindShift(ID3D11Texture2D* leftBB,
                              ID3D11Texture2D* rightBB,
                              UINT currentFrame)
{
    if (!m_bInitializationSuccessful) return;
    if (!leftBB || !rightBB || !m_ctx) return;

    // The ring is in the eye images' own format family (a copy across families is dropped by the runtime).
    D3D11_TEXTURE2D_DESC src = {};
    leftBB->GetDesc(&src);
    if (EnsureStaging(src.Format) != S_OK) return;

    // Strips left from a run of frames without kicks describe another scene: dropped, not correlated late.
    for (Slot& s : m_ring) if (s.pending && currentFrame - s.frame > kMaxAge) s.pending = false;
    for (Slot& s : m_ring)
    {
        if (s.pending || !s.tex) continue;
        m_ctx->CopySubresourceRegion(s.tex, 0,
                                     (UINT)m_dstPointLeft.x, (UINT)m_dstPointLeft.y, 0,
                                     leftBB, 0, &m_srcBoxLeft);
        m_ctx->CopySubresourceRegion(s.tex, 0,
                                     (UINT)m_dstPointRight.x, (UINT)m_dstPointRight.y, 0,
                                     rightBB, 0, &m_srcBoxRight);
        s.pending = true;
        s.frame = currentFrame;
        break;
    }

    // The worker reads the correlator's buffers until it is done; they are written only while it is idle.
    // ShiftFinder::FindShift clears the ready flag before it wakes the worker, so a result is never taken as complete
    // before the worker has run on the kick's strips.
    if (!m_bThreadReady) return;
    // Newest first: the first the GPU is done with is correlated, and every older one dropped with it.
    UINT below = ~0u;
    for (int tries = 0; tries < kRing; ++tries)
    {
        Slot* s = nullptr;
        for (Slot& c : m_ring)
            if (c.pending && c.frame < below && (!s || c.frame > s->frame)) s = &c;
        if (!s) return;
        below = s->frame;
        const int r = ReadStrips(s->tex);
        if (r == 0) continue;
        if (r < 0) { s->pending = false; continue; }
        for (Slot& c : m_ring) if (c.pending && c.frame <= below) c.pending = false;
        m_haveStrips = true;
        m_kickedFrame = below;
        ++m_kicks;
        ShiftFinder::FindShift(below);   // GetRTData (the strips just read), then the worker correlates them
        return;
    }
}

bool ShiftFinder11::GetRTData()
{
    const bool have = m_haveStrips;
    m_haveStrips = false;
    return have;
}

int ShiftFinder11::ReadStrips(ID3D11Texture2D* staging)
{
    if (!staging || !m_ctx) return -1;

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    HRESULT hr = m_ctx->Map(staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING) return 0;
    if (FAILED(hr) || !mapped.pData) return -1;

    const DWORD interlacedPitch = mapped.RowPitch * INTERLACE_STEP;
    BYTE* srcL = (BYTE*)mapped.pData;
    BYTE* srcR = (BYTE*)mapped.pData + m_FrameSizeY * interlacedPitch;

    // Luminance by the staging format (CorrelatorStagingFormat: 8-bit RGBA or BGRA/BGRX only). sRGB is read as it
    // is stored, numerically fine for luminance; B8G8R8A8 maps to the X8R8G8B8 (BGRX) converter.
    if (CorrelatorStagingIsBgr(m_stagingFormat))
    {
        convert_X8R8G8B8_ToMonochrome(srcL, interlacedPitch, m_ImageLeft,  m_FrameSizeX);
        convert_X8R8G8B8_ToMonochrome(srcR, interlacedPitch, m_ImageRight, m_SearchAreaSizeX);
    }
    else
    {
        convert_R8G8B8A8_ToMonochrome(srcL, interlacedPitch, m_ImageLeft,  m_FrameSizeX);
        convert_R8G8B8A8_ToMonochrome(srcR, interlacedPitch, m_ImageRight, m_SearchAreaSizeX);
    }

    m_ctx->Unmap(staging, 0);
    return 1;
}

} // namespace wiz3d

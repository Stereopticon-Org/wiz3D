/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The image correlator on the DX10 COM path (SwapChain10Proxy): ShiftFinder11's non-blocking staging ring with D3D10
// calls. The legacy ShiftFinder10 (AutoFocus.h) runs on the DDI interfaces of the driver-interface path and cannot serve
// here. It is the DX10 path's only depth-assist source: there is no scene-depth readback on DX10.
//
// Header-only: the wrapper's sources are compiled by DX10SharedLibrary, whose project names each file.

#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d10.h>
#include "..\S3DAPI\ImageProcessing.h"
#include "ShiftFinder11.h"      // CorrelatorStagingFormat, CorrelatorStagingIsBgr
#include "AdapterFunctions.h"   // DDILog

namespace wiz3d
{

class ShiftFinderD3D10 : public ShiftFinder
{
public:
    ShiftFinderD3D10() {}
    ~ShiftFinderD3D10() { Clear(); }

    // dev is not AddRef'd (the swap chain's device outlives the ring); rects are the per-eye BB rects, bbFormat the eye
    // images' format the staging ring is first made for (FindShift follows the source's).
    HRESULT Initialize(ID3D10Device* dev, const RECT* pLeftRect, const RECT* pRightRect, DXGI_FORMAT bbFormat)
    {
        if (m_bInitializationSuccessful) return S_OK;
        if (!dev || !pLeftRect || !pRightRect) return E_INVALIDARG;
        HRESULT hr = ShiftFinder::Initialize(const_cast<RECT*>(pLeftRect), const_cast<RECT*>(pRightRect));
        if (FAILED(hr) || !m_bInitializationSuccessful) return hr;
        m_dev = dev;
        m_bDeviceIsMultithreaded = false;   // the worker only correlates CPU buffers; strips are read here
        m_boxL = { (UINT)m_srcRectLeft.left, (UINT)m_srcRectLeft.top, 0, (UINT)m_srcRectLeft.right, (UINT)m_srcRectLeft.bottom, 1 };
        m_boxR = { (UINT)m_srcRectRight.left, (UINT)m_srcRectRight.top, 0, (UINT)m_srcRectRight.right, (UINT)m_srcRectRight.bottom, 1 };
        m_stagingW = (UINT)m_SearchAreaSizeX;
        m_stagingH = (UINT)(2 * m_FrameSizeY * 4);   // 4 = INTERLACE_STEP
        m_sourceFormat = DXGI_FORMAT_UNKNOWN;
        if (FAILED(hr = EnsureStaging(bbFormat))) { m_bInitializationSuccessful = false; return hr; }
        return S_OK;
    }

    void Clear()
    {
        ShiftFinder::Clear();   // joins the worker first
        ReleaseStaging();
        m_haveStrips = false;
        m_dev = nullptr;
        m_stagingW = m_stagingH = 0;
        m_sourceFormat = DXGI_FORMAT_UNKNOWN;
    }

    // As ShiftFinder11::FindShift: queue this frame's strips in a ring of leftBB's format family (none for a format the
    // reader cannot convert), and while the worker is idle kick it with the newest the GPU is done with.
    void FindShift(ID3D10Texture2D* leftBB, ID3D10Texture2D* rightBB, UINT currentFrame)
    {
        if (!m_bInitializationSuccessful || !leftBB || !rightBB || !m_dev) return;
        D3D10_TEXTURE2D_DESC src = {};
        leftBB->GetDesc(&src);
        if (EnsureStaging(src.Format) != S_OK) return;
        for (Slot& s : m_ring) if (s.pending && currentFrame - s.frame > kMaxAge) s.pending = false;
        for (Slot& s : m_ring)
        {
            if (s.pending || !s.tex) continue;
            m_dev->CopySubresourceRegion(s.tex, 0, (UINT)m_dstPointLeft.x, (UINT)m_dstPointLeft.y, 0, leftBB, 0, &m_boxL);
            m_dev->CopySubresourceRegion(s.tex, 0, (UINT)m_dstPointRight.x, (UINT)m_dstPointRight.y, 0, rightBB, 0, &m_boxR);
            s.pending = true;
            s.frame = currentFrame;
            break;
        }
        if (!m_bThreadReady) return;   // the worker is reading the buffers ReadStrips writes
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
            ShiftFinder::FindShift(below);   // clears the ready flag, then wakes the worker on these strips
            return;
        }
    }

    UINT KickCount() const   { return m_kicks; }
    UINT KickedFrame() const { return m_kickedFrame; }

protected:
    bool GetRTData() override
    {
        const bool have = m_haveStrips;
        m_haveStrips = false;
        return have;
    }

private:
    static const int  kRing   = 3;
    static const UINT kMaxAge = 4;
    struct Slot { ID3D10Texture2D* tex; UINT frame; bool pending; };

    ID3D10Device* m_dev = nullptr;
    Slot          m_ring[kRing] = {};
    UINT          m_stagingW = 0, m_stagingH = 0;
    DXGI_FORMAT   m_sourceFormat  = DXGI_FORMAT_UNKNOWN;   // the source format the ring was last made for
    DXGI_FORMAT   m_stagingFormat = DXGI_FORMAT_UNKNOWN;   // its CorrelatorStagingFormat
    D3D10_BOX     m_boxL = {}, m_boxR = {};
    bool          m_haveStrips = false;
    UINT          m_kicks = 0, m_kickedFrame = 0;

    void ReleaseStaging()
    {
        for (Slot& s : m_ring) { if (s.tex) s.tex->Release(); s = Slot(); }
        m_stagingFormat = DXGI_FORMAT_UNKNOWN;
    }

    // As ShiftFinder11::EnsureStaging: S_OK = a ring, S_FALSE = the format cannot be read, else creation failed.
    HRESULT EnsureStaging(DXGI_FORMAT sourceFormat)
    {
        if (sourceFormat == m_sourceFormat) return m_ring[0].tex ? S_OK : S_FALSE;
        ReleaseStaging();
        m_sourceFormat = sourceFormat;
        const DXGI_FORMAT format = CorrelatorStagingFormat(sourceFormat);
        if (format == DXGI_FORMAT_UNKNOWN)
        {
            DDILog("ShiftFinderD3D10: eye images in format %d have no luminance converter; the correlator copies nothing\n",
                   (int)sourceFormat);
            return S_FALSE;
        }
        if (!m_dev) return E_FAIL;
        D3D10_TEXTURE2D_DESC td = {};
        td.Width = m_stagingW; td.Height = m_stagingH;
        td.MipLevels = 1; td.ArraySize = 1; td.Format = format; td.SampleDesc.Count = 1;
        td.Usage = D3D10_USAGE_STAGING; td.CPUAccessFlags = D3D10_CPU_ACCESS_READ;
        HRESULT hr = S_OK;
        for (Slot& s : m_ring)
            if (FAILED(hr = m_dev->CreateTexture2D(&td, nullptr, &s.tex))) break;
        if (FAILED(hr))
        {
            DDILog("ShiftFinderD3D10: staging ring in format %d failed 0x%08lX; the correlator copies nothing\n",
                   (int)format, hr);
            ReleaseStaging();
            return hr;
        }
        m_stagingFormat = format;
        return S_OK;
    }

    // 1 read, 0 the GPU is not done, -1 unusable (failure).
    int ReadStrips(ID3D10Texture2D* staging)
    {
        D3D10_MAPPED_TEXTURE2D m = {};
        const HRESULT hr = staging->Map(0, D3D10_MAP_READ, D3D10_MAP_FLAG_DO_NOT_WAIT, &m);
        if (hr == DXGI_ERROR_WAS_STILL_DRAWING) return 0;
        if (FAILED(hr) || !m.pData) return -1;
        const DWORD pitch = m.RowPitch * 4;   // every INTERLACE_STEP-th row
        BYTE* l = (BYTE*)m.pData;
        BYTE* r = l + m_FrameSizeY * pitch;
        if (CorrelatorStagingIsBgr(m_stagingFormat))
        {
            convert_X8R8G8B8_ToMonochrome(l, pitch, m_ImageLeft, m_FrameSizeX);
            convert_X8R8G8B8_ToMonochrome(r, pitch, m_ImageRight, m_SearchAreaSizeX);
        }
        else
        {
            convert_R8G8B8A8_ToMonochrome(l, pitch, m_ImageLeft, m_FrameSizeX);
            convert_R8G8B8A8_ToMonochrome(r, pitch, m_ImageRight, m_SearchAreaSizeX);
        }
        staging->Unmap(0);
        return 1;
    }
};

} // namespace wiz3d

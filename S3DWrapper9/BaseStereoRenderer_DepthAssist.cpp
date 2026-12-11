/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// DX9 depth assist: auto-convergence, autofocus and the laser sight at the depth under it, fed by the scene's depth
// buffer, with the colour correlator (ShiftFinder9) as the fallback. See docs\stereo_controls_migration_plan.md,
// "Depth readback", "Auto-convergence", "Autofocus" and "Crosshair"; the device-free arithmetic is DepthGrid9.h.
//
// Depth source. A depth-stencil surface of the presented size (the auto depth-stencil, or one the game creates) is
// created as a sampleable depth texture in its place (CreateDepthSourceSurface), through the renderer's own
// CreateTexture, so it is a stereo pair (separate targets) or one wide texture with the left eye on top (wide target),
// exactly as this renderer makes depth textures; the game's GetDesc still reports the format it asked for, and its
// GetContainer the device. That is decided when the surface is created, from what cannot change while the game runs
// and not from whether depth assist is on, so turning it on mid-game finds the stand-ins there: MayUseDepthSource
// refuses multisampled depth, formats with no sampleable stand-in and profiles that keep depth textures mono, and has
// the per-profile off switch DepthAssistDepthBuffer. D3D9 copies depth with StretchRect only between plain surfaces, so
// a copy from a stand-in is done by a depth-writing draw instead (StretchRectDepthSource).
//
// Which depth, and when. While a frame is armed (at most kDepthSampleInterval apart), the draws on a candidate surface
// are counted per pass, a pass ending at Clear(ZBUFFER), at a switch to another candidate, or at Present; a pass of at
// least kDepthPassMinDraws draws, and more than any taken earlier in the frame, is reduced right then, before a later
// clear (the first-person weapon pass) can wipe it: the rule CSwapChain::CheckDepthBuffer uses. The pass records the
// driver projection its stereo depth-writing draws went through (synthetic or the game's, by majority), the viewport
// depth range most of them used and the depth it was cleared to, which give the depth map (DepthGrid9.h).
//
// Reduction and readback. Pixel-shader passes (res\DepthGrid.psh) take the left eye's depth to a kDepthGridWidth x
// kDepthGridHeight R32F target holding the largest invW per cell, reading every texel (DepthGrid9.h). At the next
// Present an event query is issued behind it; the grid is read back with GetRenderTargetData at a later Present, once
// the event has signalled, so the call finds the work done. The correlator runs only when no depth sample has arrived
// for kDepthLiveSeconds (or for the legacy laser sight, which draws from its shift), never in a Present that read the
// grid back, and at most kDepthSampleInterval apart; on a device without D3DCREATE_MULTITHREADED it reads its strips
// back the same way (ShiftFinder9), and where that would stall (no event queries) it is not auto-convergence's
// fallback. Nothing runs while depth assist is off and the laser sight is off: no frame is armed, and binding a depth
// surface or drawing costs a flag test.

#include "stdafx.h"
#include "BaseStereoRenderer.h"
#include "WideStereoRenderer.h"
#include "StereoRenderer_Hook.h"
#include "LaserSightRenderer9.h"
#include "Shaders/depthGridFirst.h"
#include "Shaders/depthGridFirstRAWZ.h"
#include "Shaders/depthGridMax.h"
#include "Shaders/depthCopy.h"
#include "Shaders/depthCopyRAWZ.h"

namespace ws  = wiz3d::stereo;
namespace wsd = wiz3d::stereo::dx9;

// {8C2D5F41-3B7A-4E19-9D6C-2A1F0B7E4C53}
const GUID DepthSourceTag_GUID = { 0x8c2d5f41, 0x3b7a, 0x4e19, { 0x9d, 0x6c, 0x2a, 0x1f, 0x0b, 0x7e, 0x4c, 0x53 } };
// {8C2D5F42-3B7A-4E19-9D6C-2A1F0B7E4C53}: a stand-in's DepthSourceLiveCount token.
static const GUID DepthSourceToken_GUID = { 0x8c2d5f42, 0x3b7a, 0x4e19, { 0x9d, 0x6c, 0x2a, 0x1f, 0x0b, 0x7e, 0x4c, 0x53 } };

// ---------------------------------------------------------------------------------------------------------------
// DepthSourceLiveCount: the count lives in Shared, referenced by the renderer's DepthReadback9 and by every token.

struct DepthSourceLiveCount::Shared
{
	volatile LONG	refs;
	volatile LONG	live;
	void AddRef()	{ InterlockedIncrement(&refs); }
	void Release()	{ if (InterlockedDecrement(&refs) == 0) delete this; }
};

namespace
{
	// The private data D3D releases with the stand-in: counts it while it lives.
	class DepthSourceToken : public IUnknown
	{
	public:
		explicit DepthSourceToken(DepthSourceLiveCount::Shared* pShared) : m_refs(1), m_pShared(pShared)
		{
			m_pShared->AddRef();
			InterlockedIncrement(&m_pShared->live);
		}
		STDMETHOD(QueryInterface)(REFIID riid, void** ppv)
		{
			if (!ppv)
				return E_POINTER;
			*ppv = NULL;
			if (!InlineIsEqualGUID(riid, IID_IUnknown))
				return E_NOINTERFACE;
			*ppv = static_cast<IUnknown*>(this);
			AddRef();
			return S_OK;
		}
		STDMETHOD_(ULONG, AddRef)()		{ return (ULONG)InterlockedIncrement(&m_refs); }
		STDMETHOD_(ULONG, Release)()
		{
			const LONG refs = InterlockedDecrement(&m_refs);
			if (refs == 0)
				delete this;
			return (ULONG)refs;
		}
	private:
		~DepthSourceToken()
		{
			InterlockedDecrement(&m_pShared->live);
			m_pShared->Release();
		}
		volatile LONG					m_refs;
		DepthSourceLiveCount::Shared*	m_pShared;
	};
}

DepthSourceLiveCount::DepthSourceLiveCount()
{
	m_pShared = DNew Shared;
	m_pShared->refs = 1;
	m_pShared->live = 0;
}

DepthSourceLiveCount::~DepthSourceLiveCount()
{
	m_pShared->Release();
}

LONG DepthSourceLiveCount::Get() const
{
	return m_pShared->live;
}

HRESULT DepthSourceLiveCount::Track(IDirect3DSurface9* pSurf)
{
	DepthSourceToken* pToken = DNew DepthSourceToken(m_pShared);
	// D3DSPD_IUNKNOWN: D3D holds a reference until the surface is destroyed.
	const HRESULT hr = pSurf->SetPrivateData(DepthSourceToken_GUID, (IUnknown*)pToken, sizeof(IUnknown*), D3DSPD_IUNKNOWN);
	pToken->Release();
	return hr;
}

// ---------------------------------------------------------------------------------------------------------------
// GetContainer on a stand-in, which is a texture level: the game gets what a plain depth-stencil surface gives, the
// device (the wrapper, as its GetDevice does) for whatever that answers to, and E_NOINTERFACE for a texture. The code
// hooked serves every surface of its kind, so only a stand-in called from the game is answered here.
static HRESULT (__stdcall IDirect3DSurface9::*Original_DepthSourceSurface_GetContainer)(REFIID riid, void** ppContainer);

static PROXYSTDMETHOD(DepthSourceSurface_GetContainer)(IDirect3DSurface9* This, REFIID riid, void** ppContainer)
{
	if (CalledFromApp() && ppContainer)
	{
		DepthSourceTag tag;
		DWORD size = sizeof(tag);
		if (SUCCEEDED(This->GetPrivateData(DepthSourceTag_GUID, &tag, &size)) && size == sizeof(tag) && !tag.gameTexture)
		{
			*ppContainer = NULL;
			CComPtr<IDirect3DDevice9> pDevice;
			HRESULT hr = This->GetDevice(&pDevice);		// from the wrapper: the real device
			if (FAILED(hr) || !pDevice)
				return FAILED(hr) ? hr : E_FAIL;
			CBaseStereoRenderer* pRenderer = gInfo.RouterType != ROUTER_TYPE_HOOK ? FindStereoRenderer(pDevice.p) : NULL;
			return pRenderer ? pRenderer->QueryInterface(riid, ppContainer) : pDevice->QueryInterface(riid, ppContainer);
		}
	}
	return (This->*Original_DepthSourceSurface_GetContainer)(riid, ppContainer);
}

void CBaseStereoRenderer::UnhookDepthSource()
{
	UniqueUnhookCode(this, (PVOID*)&Original_DepthSourceSurface_GetContainer);
}

namespace
{
	const DWORD		kDepthPassMinDraws		= 5;			// CSwapChain::CheckDepthBuffer's threshold for a scene pass
	const double	kDepthSampleInterval	= 1.0 / 30.0;	// snapshots, and correlator kicks, at most this often
	const double	kDepthLiveSeconds		= 0.25;			// a depth sample this recent keeps the correlator off
	const double	kEventTimeoutSeconds	= 0.25;			// an event not signalled by then is read back anyway
	const double	kStatusLogSeconds		= 5.0;			// between status lines in wiz3D_proxy.log
	const double	kSourceShownSeconds		= 0.5;			// the debug page's "source" is where samples came from this recently

	// shaderSimpleRAWZ's decode weights (res\Shaders.psh), for .a, .r and .g.
	const float		kRawzDecode[3] = { 0.996093809371817670572857294849f, 0.0038909914428586627756752238080039f,
									   1.5199185323666651467481343000015e-5f };

	// The reduction's quad: 16 tap coordinates in 8 four-component sets (res\DepthGrid.psh).
	struct DepthGridVertex
	{
		float x, y, z, rhw;
		float t[8][4];
	};
	const DWORD kDepthGridFVF = D3DFVF_XYZRHW | D3DFVF_TEX8 |
		D3DFVF_TEXCOORDSIZE4(0) | D3DFVF_TEXCOORDSIZE4(1) | D3DFVF_TEXCOORDSIZE4(2) | D3DFVF_TEXCOORDSIZE4(3) |
		D3DFVF_TEXCOORDSIZE4(4) | D3DFVF_TEXCOORDSIZE4(5) | D3DFVF_TEXCOORDSIZE4(6) | D3DFVF_TEXCOORDSIZE4(7);

	// References to the render targets and the depth-stencil the wrapper has bound, held across a pass of its own that
	// unbinds them: SurfaceData keeps raw pointers for ApplyAll to rebind, and the device's binding may be the only
	// reference the game left on a surface.
	struct BoundSurfacesHold
	{
		CComPtr<IDirect3DSurface9> rt[D3D_MAX_SIMULTANEOUS_RENDERTARGETS];
		CComPtr<IDirect3DSurface9> ds;

		BoundSurfacesHold(const std::vector<SurfaceData>& renderTargets, IDirect3DSurface9* pDepthStencil)
		{
			for (size_t i = 0; i < renderTargets.size() && i < D3D_MAX_SIMULTANEOUS_RENDERTARGETS; ++i)
				rt[i] = renderTargets[i].m_pMainSurf;
			ds = pDepthStencil;
		}
	};

	double SecondsSince(const LARGE_INTEGER& then, const LARGE_INTEGER& now, const LARGE_INTEGER& freq)
	{
		if (then.QuadPart == 0 || freq.QuadPart == 0)
			return 1e9;
		return double(now.QuadPart - then.QuadPart) / double(freq.QuadPart);
	}

	// The part of the game's frame the viewer sees: display scaling may crop it (CBaseSwapChain::DoScaling).
	ws::FrameRect DisplayedFrameOf(CBaseSwapChain* pSwapChain)
	{
		if (!pSwapChain->m_bScalingEnabled)
			return ws::FullFrame();
		const RECT& full = pSwapChain->m_LeftViewRectBeforeScaling;
		const RECT& src = pSwapChain->m_SrcLeft;
		return wsd::DisplayedFrame(full.left, full.top, full.right, full.bottom, src.left, src.top, src.right, src.bottom);
	}

	// Where one eye's image is in the back buffer the overlays and the correlator see (after display scaling).
	wsd::EyeImageGeometry EyeGeometryOf(CBaseSwapChain* pSwapChain, bool bLeft)
	{
		const RECT& view = bLeft ? pSwapChain->m_LeftViewRect : pSwapChain->m_RightViewRect;
		if (!pSwapChain->m_bScalingEnabled)
			return wsd::MakeEyeImageGeometry(view.left, view.top, view.right, view.bottom,
				view.right - view.left, view.right - view.left);
		const RECT& dst = bLeft ? pSwapChain->m_DstLeft : pSwapChain->m_DstRight;
		const RECT& src = bLeft ? pSwapChain->m_SrcLeft : pSwapChain->m_SrcRight;
		const RECT& full = bLeft ? pSwapChain->m_LeftViewRectBeforeScaling : pSwapChain->m_RightViewRectBeforeScaling;
		return wsd::MakeEyeImageGeometry(dst.left, dst.top, dst.right, dst.bottom, src.right - src.left, full.right - full.left);
	}

	const char* DepthAssistModeName(int mode)
	{
		switch (mode)
		{
		case DEPTH_ASSIST_AUTOCONVERGENCE:	return "auto-convergence";
		case DEPTH_ASSIST_AUTOFOCUS:		return "autofocus";
		default:							return "off";
		}
	}

	const char* DepthSampleSourceName(int source)
	{
		return source == 1 ? "depth buffer" : (source == 2 ? "correlator" : "none");
	}

	// 1 / invW for the debug page: the distance, in the convergence's unit.
	void FormatDistance(char* text, size_t size, float invW)
	{
		if (!ws::IsDepthSample(invW))
			_snprintf_s(text, size, _TRUNCATE, "-");
		else if (invW == 0.f)
			_snprintf_s(text, size, _TRUNCATE, "inf");
		else
			_snprintf_s(text, size, _TRUNCATE, "%.4g", 1.f / invW);
	}
}

const char* DepthSourceStatusName(int status)
{
	switch (status)
	{
	case dssReading:			return "reading";
	case dssSwitchedOff:		return "switched off";
	case dssMultisampled:		return "multisampled";
	case dssMonoDepthTextures:	return "mono depth textures";
	case dssFormat:				return "no sampleable format";
	case dssNotStereo:			return "stand-in not stereo";
	case dssNoSurface:			return "no presented-size depth surface";
	case dssNoScenePass:		return "no scene pass on it";
	case dssNoProjection:		return "no depth map for the pass";
	case dssResources:			return "resources failed";
	default:					return "?";
	}
}

// ---------------------------------------------------------------------------------------------------------------

DepthReadback9::DepthReadback9()
{
	ZeroMemory(cells, sizeof(cells));
	ZeroMemory(&harvested, sizeof(harvested));
	ReleaseDevice();
}

void DepthReadback9::ReleaseResources()
{
	for (int i = 0; i < kSlots; ++i)
	{
		slots[i].pGrid.Release();
		slots[i].pGridSurf.Release();
		slots[i].pSysMem.Release();
		slots[i].pEvent.Release();
		slots[i].pending = false;
		slots[i].issued.QuadPart = 0;
	}
	for (int k = 0; k < wsd::kDepthGridMaxLevels; ++k)
		pLevels[k].Release();
	levelCount = 0;
	levelsForWidth = levelsForHeight = 0;
	pFirst.Release();
	pFirstRAWZ.Release();
	pMax.Release();
	pCopy.Release();
	pCopyRAWZ.Release();
	pCopyTarget.Release();
	copyTargetWidth = copyTargetHeight = 0;
}

// liveSurfaces is not touched: stand-ins the game keeps across a D3D9Ex Reset are still stand-ins after it.
void DepthReadback9::ReleaseDevice()
{
	ReleaseResources();
	failed = false;
	createStatus = dssNoSurface;
	boundIsCandidate = false;
	ZeroMemory(&boundTag, sizeof(boundTag));
	pPassSurf.Release();
	ZeroMemory(&passTag, sizeof(passTag));
	pass.Reset();
	pClearedSurf = NULL;
	clearedZ = 1.f;
	ZeroMemory(&vs, sizeof(vs));
	ZeroMemory(&fixed, sizeof(fixed));
	armed = false;
	writeSlot = -1;
	wroteThisFrame = false;
	bestDraws = 0;
	frameReason = dssNoScenePass;
	frameStatus = dssNoScenePass;
	lastArm.QuadPart = 0;
	lastSample.QuadPart = 0;
	wanted = false;
	wantedSince.QuadPart = 0;
}

DepthAssistSC9::DepthAssistSC9()
{
	ResetLoops();
	kickCorrelator = false;
	correlatorPending = false;
	correlatorSeparation = correlatorConvergence = correlatorFrameWidth = 0.f;
	lastCorrelatorKick.QuadPart = 0;
	source = 0;
	lastSampleTime.QuadPart = 0;
	nearestInvW = aimInvW = ws::kNoDepthSample;
	mapKind = wsd::DepthMapNone;
	target = applied = 0.f;
	samplesThisSecond = 0;
	secondStart.QuadPart = 0;
	sampleRate = 0.f;
	loggedSource = loggedStatus = -1;
	loggedCorrelatorOff = false;
	lastStatusLog.QuadPart = 0;
}

void DepthAssistSC9::ResetLoops()
{
	autoConvergence.Reset();
	autofocus.Reset();
	aim.Reset();
	lastManual = 0.f;
	haveLastManual = false;
	sampleKind = wsd::DepthMapNone;
	minConvergence = 0.f;
}

void DepthAssistSC9::OnDeviceReset()
{
	kickCorrelator = false;
	correlatorPending = false;
}

// ---------------------------------------------------------------------------------------------------------------
// The depth source.

bool CBaseStereoRenderer::MayUseDepthSource(D3DFORMAT Format, D3DMULTISAMPLE_TYPE MultiSample,
											D3DFORMAT* pTextureFormat, int* pStatus)
{
	int status = dssReading;
	D3DFORMAT textureFormat = D3DFMT_UNKNOWN;
	if (!gInfo.DepthAssistDepthBuffer)
		status = dssSwitchedOff;
	else if (MultiSample != D3DMULTISAMPLE_NONE)
		status = dssMultisampled;
	else if (gInfo.MonoDepthStencilTextures)
		status = dssMonoDepthTextures;
	else
	{
		// DetectDepthStencilTextureFormat's probe. The stand-in must keep the stencil a D24S8 surface has, which DF24
		// does not; lockable, float and the exotic formats have nothing that keeps what the game relies on.
		switch (Format)
		{
		case D3DFMT_D16:
			textureFormat = m_DepthTexturesFormat16;
			break;
		case D3DFMT_D24X8:
		case D3DFMT_D32:
			textureFormat = m_DepthTexturesFormat24;
			break;
		case D3DFMT_D24S8:
			textureFormat = m_DepthTexturesFormat24 != FOURCC_DF24 ? m_DepthTexturesFormat24 : D3DFMT_UNKNOWN;
			break;
		default:
			break;
		}
		if (textureFormat == D3DFMT_UNKNOWN)
			status = dssFormat;
	}
	if (pTextureFormat)
		*pTextureFormat = textureFormat;
	if (pStatus)
		*pStatus = status;
	return status == dssReading;
}

bool CBaseStereoRenderer::IsPresentedDepthSize(UINT Width, UINT Height)
{
	CBaseSwapChain* pSwapChain = m_SwapChains.size() ? GetBaseSC() : NULL;
	return pSwapChain && (LONG)Width == pSwapChain->m_BackBufferSizeBeforeScaling.cx &&
		(LONG)Height == pSwapChain->m_BackBufferSizeBeforeScaling.cy;
}

HRESULT CBaseStereoRenderer::CreateDepthSourceSurface(UINT Width, UINT Height, D3DFORMAT Format,
													  D3DMULTISAMPLE_TYPE MultiSample, IDirect3DSurface9** ppSurface)
{
	INSIDE;
	if (!ppSurface)
		return D3DERR_INVALIDCALL;
	*ppSurface = NULL;

	D3DFORMAT textureFormat;
	int status;
	if (!MayUseDepthSource(Format, MultiSample, &textureFormat, &status))
	{
		m_DepthReadback.createStatus = status;
		return E_FAIL;
	}

	HRESULT hResult = S_OK;
	CComPtr<IDirect3DTexture9> pTex;
	// The wide target's narrow per-eye twins are only for a texture the game samples, which a stand-in never is; the
	// legacy extract path latches them, so they are kept while it (or the debug replacement) is on.
	m_bDepthSourceNoTwins = !(GINFO_REPLACEDSSURFACES || gInfo.ExtractDepthBuffer);
	m_bCreatingDepthSource = true;
	NSCALL(CreateTexture(Width, Height, 1, D3DUSAGE_DEPTHSTENCIL, textureFormat, D3DPOOL_DEFAULT, &pTex, NULL)); // use internal method
	m_bCreatingDepthSource = false;
	m_bDepthSourceNoTwins = false;
	CComPtr<IDirect3DSurface9> pSurf;
	if (SUCCEEDED(hResult) && pTex)
		NSCALL(pTex->GetSurfaceLevel(0, &pSurf));
	if (FAILED(hResult) || !pSurf)
	{
		m_DepthReadback.createStatus = dssResources;
		return FAILED(hResult) ? hResult : E_FAIL;
	}

	DepthSourceTag tag;
	ZeroMemory(&tag, sizeof(tag));
	tag.originalFormat = Format;
	tag.textureFormat = textureFormat;
	tag.eyeWidth = Width;
	tag.eyeHeight = Height;

	// The game must get a surface that behaves as the one it asked for would have: a stereo pair or a wide surface,
	// whose GetDesc reports the format it asked for.
	bool bStereo = false;
	CComPtr<IWideSurfaceData> pWideData;
	DWORD size = sizeof(IUnknown*);
	if (SUCCEEDED(pSurf->GetPrivateData(__uuidof(IWideSurfaceData), (void*)&pWideData, &size)) && pWideData)
	{
		D3DSURFACE_DESC desc;
		NSCALL(pSurf->GetDesc(&desc));
		const SIZE* pOffset = pWideData->GetOffset();
		bStereo = SUCCEEDED(hResult) && pOffset->cx == 0 && pOffset->cy == (LONG)Height &&
			desc.Width == Width && desc.Height == HEIGHTMUL * Height;
		tag.wide = TRUE;
		tag.textureHeight = desc.Height;
		if (bStereo)
			pWideData->SetFormat(Format);	// Wide::Proxy_GetDesc reports it to the game
	}
	else
	{
		// CreateTexture pairs the textures; SurfaceData::Init finds a depth surface's twin on the surface itself, so the
		// level-0 surfaces are paired here.
		CComPtr<IDirect3DTexture9> pRightTex;
		GetStereoObject(pTex.p, &pRightTex);
		CComPtr<IDirect3DSurface9> pRightSurf;
		if (pRightTex)
			pRightTex->GetSurfaceLevel(0, &pRightSurf);
		bStereo = pRightSurf != NULL;
		tag.wide = FALSE;
		tag.textureHeight = Height;
		if (bStereo)
		{
			CComPtr<IDirect3DSurface9> pPaired;
			GetStereoObject(pSurf, &pPaired);
			if (pPaired != pRightSurf)
				SetStereoObject(pSurf, pRightSurf);
			void** p = *(void***)pSurf.p;
			UniqueHookCode(this, p[12], NonWide::Proxy_DepthTexSurface_GetDesc, (PVOID*)&NonWide::Original_DepthTexSurface_GetDesc);
		}
	}
	bool bTagged = false;
	if (bStereo)
	{
		NSCALL(pSurf->SetPrivateData(DepthSourceTag_GUID, &tag, sizeof(tag), 0));
		if (SUCCEEDED(hResult))
			NSCALL(m_DepthReadback.liveSurfaces.Track(pSurf));
		bTagged = SUCCEEDED(hResult);
	}
	if (!bTagged)
	{
		// The texture is dropped: take back the latch the legacy extract path may have put on it.
		CBaseSwapChain* pSwapChain = GetBaseSC();
		if (pSwapChain && pSwapChain->m_pMainDepthStencilSurface == pSurf)
		{
			pSwapChain->m_pMainDepthStencilSurface.Release();
			pSwapChain->m_pLeftDepthStencilTexture.Release();
			pSwapChain->m_pRightDepthStencilTexture.Release();
		}
		m_DepthReadback.createStatus = bStereo ? dssResources : dssNotStereo;
		return E_FAIL;
	}

	// GetContainer as for a plain surface (the hook passes every other surface of this kind through).
	void** p = *(void***)pSurf.p;
	UniqueHookCode(this, p[11], Proxy_DepthSourceSurface_GetContainer, (PVOID*)&Original_DepthSourceSurface_GetContainer);
	DEBUG_TRACE1(_T("\tReplaced DS surface by texture (%s, depth source)\n"), GetFormatString(textureFormat));
	*ppSurface = pSurf.Detach();
	return S_OK;
}

void CBaseStereoRenderer::OnDepthStencilBound()
{
	DepthReadback9& r = m_DepthReadback;
	r.boundIsCandidate = false;
	// Only an armed frame counts draws; arming calls this again for the surface bound then.
	if (!r.armed)
		return;
	IDirect3DSurface9* pSurf = m_DepthStencil.m_pMainSurf;
	if (!pSurf)
		return;
	DWORD size = sizeof(r.boundTag);
	if (FAILED(pSurf->GetPrivateData(DepthSourceTag_GUID, &r.boundTag, &size)) || size != sizeof(r.boundTag))
		return;
	r.boundIsCandidate = true;
	// Another candidate: the open pass is over, its surface keeping its depth until it is next cleared.
	if (r.pPassSurf && r.pPassSurf != pSurf)
		EndDepthPass();
}

void CBaseStereoRenderer::OnDepthClear(float Z)
{
	DepthReadback9& r = m_DepthReadback;
	if (!r.boundIsCandidate)
		return;
	IDirect3DSurface9* pSurf = m_DepthStencil.m_pMainSurf;
	if (r.pPassSurf == pSurf)
		EndDepthPass();
	r.pClearedSurf = pSurf;
	r.clearedZ = Z;
}

// AfterDrawCall, while a frame is armed and a candidate is bound.
void CBaseStereoRenderer::CountDepthPassDraw()
{
	DepthReadback9& r = m_DepthReadback;
	IDirect3DSurface9* pSurf = m_DepthStencil.m_pMainSurf;
	if (r.pPassSurf != pSurf)
	{
		if (r.pPassSurf)
			EndDepthPass();
		r.pPassSurf = pSurf;
		r.passTag = r.boundTag;
		r.pass.Reset();
		if (r.pClearedSurf == pSurf)
		{
			r.pass.clearZ = r.clearedZ;
			r.pass.haveClearZ = true;
		}
	}
	DepthPassStats& pass = r.pass;
	++pass.draws;

	// The draws that decide the depth map: stereo (shifted, so their unit is the convergence's) and writing depth. A
	// shader draw votes for the map whose unit is the w its x += e * (w - C) was applied on: SetViewStages' choice of
	// path, restated in ShaderDrawDepthKind.
	if (!m_bRenderInStereo || !m_dwZWriteEnable)
		return;
	int kind = wsd::DepthMapNone;
	float m22 = 0.f, m23 = 0.f;
	if (m_Pipeline == Shader)
	{
		const auto& shaderData = m_VSPipelineData.m_CurrentShaderData;
		int path = wsd::ShaderPathDriverProjection;
		const float* pOwnMatrix = NULL;
		bool bOwnTransposed = false;
		if (shaderData.stereoShader != NULL)
		{
			if (gInfo.VertexShaderModificationMethod >= 2)
				path = wsd::ShaderPathOwnClipW;
		}
		else if (gInfo.CheckOnlyProjectionMatrix && m_bOnlyProjectionMatrix)
		{
			path = wsd::ShaderPathOwnProjection;
			if (shaderData.matricesData.matrixSize > 0)
			{
				pOwnMatrix = &GetVSMatrix(0)._11;
				bOwnTransposed = shaderData.matricesData.matrix[0].matrixIsTransposed != 0;
			}
		}
		kind = wsd::ShaderDrawDepthKind(path, r.vs.synthetic, r.vs.haveRow, r.vs.m22, r.vs.m23, pOwnMatrix, bOwnTransposed,
			m22, m23);
	}
	else if (m_Pipeline == Fixed && r.fixed.haveRow)
	{
		kind = wsd::DepthMapGame;
		m22 = r.fixed.m22;
		m23 = r.fixed.m23;
	}
	if (kind == wsd::DepthMapSynthetic)
	{
		++pass.syntheticDraws;
		pass.syntheticQ = r.vs.syntheticQ;
		pass.lastKind = wsd::DepthMapSynthetic;
	}
	else if (kind == wsd::DepthMapGame)
	{
		++pass.gameDraws;
		pass.gameM22 = m22;
		pass.gameM23 = m23;
		pass.lastKind = wsd::DepthMapGame;
	}
	else
		return;

	const float minZ = m_ViewPort.MinZ, maxZ = m_ViewPort.MaxZ;
	int i = 0;
	while (i < pass.ranges && !(pass.minZ[i] == minZ && pass.maxZ[i] == maxZ))
		++i;
	if (i == pass.ranges)
	{
		if (pass.ranges == DepthPassStats::kRanges)
			return;
		pass.minZ[i] = minZ;
		pass.maxZ[i] = maxZ;
		pass.rangeDraws[i] = 0;
		++pass.ranges;
	}
	++pass.rangeDraws[i];
}

// A pass is over: reduce it if the frame is armed and it is the scene so far.
void CBaseStereoRenderer::EndDepthPass()
{
	DepthReadback9& r = m_DepthReadback;
	CComPtr<IDirect3DSurface9> pSurf;
	pSurf.Attach(r.pPassSurf.Detach());
	const DepthPassStats pass = r.pass;
	const DepthSourceTag tag = r.passTag;
	r.pass.Reset();
	if (!pSurf || !r.armed || r.writeSlot < 0)
		return;
	if (pass.draws < kDepthPassMinDraws || pass.draws <= r.bestDraws)
		return;
	DepthSnapshot9 snapshot;
	if (!MakeDepthSnapshot(pass, snapshot))
	{
		if (!r.wroteThisFrame)
			r.frameReason = dssNoProjection;
		return;
	}
	if (!ReduceDepthPass(pSurf, tag, snapshot))
		return;
	r.bestDraws = pass.draws;
	r.wroteThisFrame = true;
	r.slots[r.writeSlot].snapshot = snapshot;
}

// The depth map of a pass: the driver projection most of its stereo depth-writing draws went through (the latest
// one's on a tie), under the viewport depth range most of them used.
bool CBaseStereoRenderer::MakeDepthSnapshot(const DepthPassStats& pass, DepthSnapshot9& snapshot)
{
	ZeroMemory(&snapshot, sizeof(snapshot));
	int kind = pass.lastKind;
	if (pass.gameDraws > pass.syntheticDraws)
		kind = wsd::DepthMapGame;
	else if (pass.syntheticDraws > pass.gameDraws)
		kind = wsd::DepthMapSynthetic;
	int range = -1;
	for (int i = 0; i < pass.ranges; ++i)
		if (range < 0 || pass.rangeDraws[i] > pass.rangeDraws[range])
			range = i;
	if (kind == wsd::DepthMapNone || range < 0)
		return false;
	const float minZ = pass.minZ[range], maxZ = pass.maxZ[range];
	const bool bMap = kind == wsd::DepthMapSynthetic ?
		wsd::SyntheticDepthMap(pass.syntheticQ, minZ, maxZ, snapshot.map) :
		wsd::GameDepthMap(pass.gameM22, pass.gameM23, minZ, maxZ, snapshot.map);
	if (!bMap)
		return false;
	snapshot.minZ = minZ;
	snapshot.maxZ = maxZ;
	// Sky: what the surface was cleared to; with no clear seen, the end of the buffer's range that is farther.
	float clearZ = pass.clearZ;
	if (!pass.haveClearZ)
		clearZ = ws::DepthToInvW(snapshot.map, 0.f) < ws::DepthToInvW(snapshot.map, 1.f) ? 0.f : 1.f;
	snapshot.skyInvW = ws::SkyInvW(snapshot.map, clearZ);
	snapshot.kind = kind;
	snapshot.separation = m_StereoFrame.separation;
	snapshot.convergence = m_StereoConvergence;
	snapshot.eyeSepLeft = m_StereoCamera.GetCamera(VIEWINDEX_LEFT).Separation;
	snapshot.draws = pass.draws;
	return true;
}

bool CBaseStereoRenderer::EnsureDepthGridResources(const DepthSourceTag& tag)
{
	DepthReadback9& r = m_DepthReadback;
	if (r.failed)
		return false;
	HRESULT hResult = S_OK;
	bool bOk = true;
	if (!r.pFirst)
		bOk = SUCCEEDED(m_Direct3DDevice.CreatePixelShader((DWORD*)g_ps20_depthGridFirst, &r.pFirst));
	if (bOk && !r.pMax)
		bOk = SUCCEEDED(m_Direct3DDevice.CreatePixelShader((DWORD*)g_ps20_depthGridMax, &r.pMax));
	if (bOk && tag.textureFormat == FOURCC_RAWZ && !r.pFirstRAWZ)
		bOk = SUCCEEDED(m_Direct3DDevice.CreatePixelShader((DWORD*)g_ps21_depthGridFirstRAWZ, &r.pFirstRAWZ));

	if (bOk && (r.levelsForWidth != tag.eyeWidth || r.levelsForHeight != tag.eyeHeight))
	{
		for (int k = 0; k < wsd::kDepthGridMaxLevels; ++k)
			r.pLevels[k].Release();
		r.levelsForWidth = r.levelsForHeight = 0;
		r.levelCount = wsd::PlanDepthGridLevels((int)tag.eyeWidth, (int)tag.eyeHeight, r.levels, wsd::kDepthGridMaxLevels);
		bOk = r.levelCount > 0;
		for (int k = 0; bOk && k + 1 < r.levelCount; ++k)
		{
			NSCALL(m_Direct3DDevice.CreateTexture(r.levels[k].width, r.levels[k].height, 1, D3DUSAGE_RENDERTARGET,
				D3DFMT_R32F, D3DPOOL_DEFAULT, &r.pLevels[k], NULL));
			bOk = SUCCEEDED(hResult) && r.pLevels[k];
		}
		if (bOk)
		{
			r.levelsForWidth = tag.eyeWidth;
			r.levelsForHeight = tag.eyeHeight;
		}
	}

	for (int i = 0; bOk && i < DepthReadback9::kSlots; ++i)
	{
		DepthReadback9::Slot& slot = r.slots[i];
		if (slot.pGrid)
			continue;
		NSCALL(m_Direct3DDevice.CreateTexture(ws::kDepthGridWidth, ws::kDepthGridHeight, 1, D3DUSAGE_RENDERTARGET,
			D3DFMT_R32F, D3DPOOL_DEFAULT, &slot.pGrid, NULL));
		if (SUCCEEDED(hResult) && slot.pGrid)
			NSCALL(slot.pGrid->GetSurfaceLevel(0, &slot.pGridSurf));
		if (SUCCEEDED(hResult) && slot.pGridSurf)
			NSCALL(m_Direct3DDevice.CreateOffscreenPlainSurface(ws::kDepthGridWidth, ws::kDepthGridHeight, D3DFMT_R32F,
				D3DPOOL_SYSTEMMEM, &slot.pSysMem, NULL));
		bOk = SUCCEEDED(hResult) && slot.pGrid && slot.pGridSurf && slot.pSysMem;
		// Without an event query the grid is read back at the next Present, which then waits for the reduction.
		if (bOk && FAILED(m_Direct3DDevice.CreateQuery(D3DQUERYTYPE_EVENT, &slot.pEvent)))
			slot.pEvent.Release();
	}

	if (!bOk)
	{
		DEBUG_TRACE1(_T("Depth assist: depth readback resources failed, using the correlator\n"));
		r.ReleaseResources();
		r.failed = true;
	}
	return bOk;
}

// One reduction pass into the bound render target: outWidth x outHeight from the region (x0, y0, width, height) of the
// bound texWidth x texHeight texture (DepthGridPassCoords).
void CBaseStereoRenderer::DrawDepthGridPass(int outWidth, int outHeight, float x0, float y0, float width, float height,
											float texWidth, float texHeight)
{
	HRESULT hResult = S_OK;
	float coords[4][wsd::kDepthGridTaps][2];
	wsd::DepthGridPassCoords(x0, y0, width, height, texWidth, texHeight, outWidth, outHeight, coords);
	DepthGridVertex vertex[4];
	for (int corner = 0; corner < 4; ++corner)
	{
		DepthGridVertex& v = vertex[corner];
		v.x = (corner & 1) ? outWidth - 0.5f : -0.5f;
		v.y = (corner & 2) ? outHeight - 0.5f : -0.5f;
		v.z = 0.f;
		v.rhw = 1.f;
		for (int tap = 0; tap < wsd::kDepthGridTaps; ++tap)
		{
			v.t[tap / 2][(tap % 2) * 2 + 0] = coords[corner][tap][0];
			v.t[tap / 2][(tap % 2) * 2 + 1] = coords[corner][tap][1];
		}
	}
	D3DVIEWPORT9 viewport = { 0, 0, (DWORD)outWidth, (DWORD)outHeight, 0.f, 1.f };
	NSCALL(m_Direct3DDevice.SetViewport(&viewport));
	NSCALL(m_Direct3DDevice.DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, vertex, sizeof(vertex[0])));
}

// The reduction of the left eye of pSurf's texture into this frame's slot. Every piece of device state it touches is
// captured first and restored after (CaptureAll / ApplyAll, the wrapper's pattern for its own draws).
bool CBaseStereoRenderer::ReduceDepthPass(IDirect3DSurface9* pSurf, const DepthSourceTag& tag, const DepthSnapshot9& snapshot)
{
	DepthReadback9& r = m_DepthReadback;
	if (m_bInStateBlock)	// the game is recording a state block: our state changes would end up in it
		return false;
	if (!m_pSavedState)		// CaptureAll could not restore what this changes
		return false;
	HRESULT hResult = S_OK;
	CComPtr<IDirect3DTexture9> pTex;
	if (FAILED(pSurf->GetContainer(__uuidof(IDirect3DTexture9), (void**)&pTex)) || !pTex)
		return false;
	if (!EnsureDepthGridResources(tag))
	{
		r.frameReason = dssResources;
		return false;
	}
	IDirect3DPixelShader9* pFirstShader = tag.textureFormat == FOURCC_RAWZ ? r.pFirstRAWZ.p : r.pFirst.p;
	DepthReadback9::Slot& slot = r.slots[r.writeSlot];

	vbs* vb;
	CaptureAll(vb);
	float savedConstants[8];
	NSCALL(m_Direct3DDevice.GetPixelShaderConstantF(0, savedConstants, 2));
	UINT savedFreq0 = 1;
	NSCALL(m_Direct3DDevice.GetStreamSourceFreq(0, &savedFreq0));
	// The device may hold the only reference to what is bound (ApplyAll rebinds the wrapper's raw pointers).
	BoundSurfacesHold hold(m_RenderTarget, m_DepthStencil.m_pMainSurf);
	const bool bInScene = m_bRenderScene;
	if (!bInScene)
		NSCALL(m_Direct3DDevice.BeginScene());

	NSCALL(m_Direct3DDevice.SetDepthStencilSurface(NULL));		// the texture sampled is the depth surface
	for (DWORD i = 1; i < m_dwNumSimultaneousRTs; i++)
		NSCALL(m_Direct3DDevice.SetRenderTarget(i, NULL));
	NSCALL(m_Direct3DDevice.SetVertexShader(NULL));
	NSCALL(m_Direct3DDevice.SetFVF(kDepthGridFVF));
	NSCALL(m_Direct3DDevice.SetStreamSourceFreq(0, 1));		// DrawPrimitiveUP after an instanced draw
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ZENABLE, D3DZB_FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ZWRITEENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_STENCILENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SEPARATEALPHABLENDENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ALPHATESTENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_FOGENABLE, FALSE));		// fog would be blended into a ps_2_0 output
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_FILLMODE, D3DFILL_SOLID));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SHADEMODE, D3DSHADE_GOURAUD));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_CLIPPLANEENABLE, 0));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_COLORWRITEENABLE, 0xF));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SRGBWRITEENABLE, FALSE));
	for (DWORD i = 0; i < 8; i++)
	{
		// Wrapping would change how the tap coordinates interpolate.
		NSCALL(m_Direct3DDevice.SetRenderState((D3DRENDERSTATETYPE)(D3DRS_WRAP0 + i), 0));
		NSCALL(m_Direct3DDevice.SetTextureStageState(i, D3DTSS_TEXCOORDINDEX, i));
		NSCALL(m_Direct3DDevice.SetTextureStageState(i, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE));
	}
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MAXMIPLEVEL, 0));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MIPMAPLODBIAS, 0));	// also turns off ATI's Fetch4
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_SRGBTEXTURE, FALSE));
	const float b = snapshot.map.b;
	const float constants[8] = { snapshot.map.a, b, 0.f, 0.f,
		kRawzDecode[0] * b, kRawzDecode[1] * b, kRawzDecode[2] * b, 0.f };
	NSCALL(m_Direct3DDevice.SetPixelShaderConstantF(0, constants, 2));

	bool bOk = true;
	for (int k = 0; bOk && k < r.levelCount; ++k)
	{
		IDirect3DTexture9* pDest = k + 1 == r.levelCount ? slot.pGrid.p : r.pLevels[k].p;
		CComPtr<IDirect3DSurface9> pDestSurf;
		bOk = SUCCEEDED(pDest->GetSurfaceLevel(0, &pDestSurf)) &&
			SUCCEEDED(m_Direct3DDevice.SetRenderTarget(0, pDestSurf));
		if (!bOk)
			break;
		if (k == 0)
		{
			NSCALL(m_Direct3DDevice.SetTexture(0, pTex));
			NSCALL(m_Direct3DDevice.SetPixelShader(pFirstShader));
			DrawDepthGridPass(r.levels[0].width, r.levels[0].height, 0.f, 0.f, (float)tag.eyeWidth, (float)tag.eyeHeight,
				(float)tag.eyeWidth, (float)tag.textureHeight);
		}
		else
		{
			const wsd::DepthGridLevel& prev = r.levels[k - 1];
			NSCALL(m_Direct3DDevice.SetTexture(0, r.pLevels[k - 1]));
			NSCALL(m_Direct3DDevice.SetPixelShader(r.pMax));
			DrawDepthGridPass(r.levels[k].width, r.levels[k].height, 0.f, 0.f, (float)prev.width, (float)prev.height,
				(float)prev.width, (float)prev.height);
		}
		bOk = SUCCEEDED(hResult);
	}
	NSCALL(m_Direct3DDevice.SetTexture(0, NULL));

	if (!bInScene)
		NSCALL(m_Direct3DDevice.EndScene());
	NSCALL(m_Direct3DDevice.SetPixelShaderConstantF(0, savedConstants, 2));
	ApplyAll(vb);
	NSCALL(m_Direct3DDevice.SetStreamSourceFreq(0, savedFreq0));	// whether or not the state block holds it
	return bOk;
}

void CBaseStereoRenderer::FinishDepthFrame(CBaseSwapChain* pSwapChain)
{
	DepthReadback9& r = m_DepthReadback;
	if (pSwapChain != GetBaseSC())
		return;
	if (r.pPassSurf)
		EndDepthPass();
	if (r.armed)
	{
		if (r.wroteThisFrame && r.writeSlot >= 0)
		{
			DepthReadback9::Slot& slot = r.slots[r.writeSlot];
			if (slot.pEvent)
				slot.pEvent->Issue(D3DISSUE_END);
			slot.pending = true;
			QueryPerformanceCounter(&slot.issued);
			r.frameStatus = dssReading;
		}
		else
			r.frameStatus = r.frameReason;
	}
	r.armed = false;
	r.boundIsCandidate = false;
	r.wroteThisFrame = false;
	r.writeSlot = -1;
	r.bestDraws = 0;
}

// The newest grid whose reduction has finished, into r.cells and r.harvested; older finished ones are dropped.
bool CBaseStereoRenderer::HarvestDepthGrid()
{
	DepthReadback9& r = m_DepthReadback;
	LARGE_INTEGER now;
	QueryPerformanceCounter(&now);
	int pick = -1;
	for (int i = 0; i < DepthReadback9::kSlots; ++i)
	{
		DepthReadback9::Slot& slot = r.slots[i];
		if (!slot.pending)
			continue;
		if (slot.pEvent)
		{
			const HRESULT hr = slot.pEvent->GetData(NULL, 0, 0);
			if (hr == S_FALSE && SecondsSince(slot.issued, now, m_nFreq) < kEventTimeoutSeconds)
				continue;
			if (FAILED(hr))
			{
				slot.pending = false;
				continue;
			}
		}
		if (pick >= 0 && r.slots[pick].issued.QuadPart > slot.issued.QuadPart)
		{
			slot.pending = false;
			continue;
		}
		if (pick >= 0)
			r.slots[pick].pending = false;
		pick = i;
	}
	if (pick < 0)
		return false;

	DepthReadback9::Slot& slot = r.slots[pick];
	slot.pending = false;
	HRESULT hResult = S_OK;
	NSCALL(m_Direct3DDevice.GetRenderTargetData(slot.pGridSurf, slot.pSysMem));
	if (FAILED(hResult))
		return false;
	D3DLOCKED_RECT locked;
	NSCALL(slot.pSysMem->LockRect(&locked, NULL, D3DLOCK_READONLY));
	if (FAILED(hResult))
		return false;
	for (int y = 0; y < ws::kDepthGridHeight; ++y)
		memcpy(&r.cells[y * ws::kDepthGridWidth], (const BYTE*)locked.pBits + y * locked.Pitch, ws::kDepthGridWidth * sizeof(float));
	slot.pSysMem->UnlockRect();
	r.harvested = slot.snapshot;
	r.lastSample = now;
	return true;
}

void CBaseStereoRenderer::ReleaseDepthReadback()
{
	m_DepthReadback.ReleaseDevice();
}

// ---------------------------------------------------------------------------------------------------------------
// StretchRect and the stand-ins. D3D9 copies depth with StretchRect only between plain depth-stencil surfaces (not
// texture levels; the whole surface, no stretching), so with a stand-in on either side the real call fails. A copy from
// a stand-in is made instead by a draw into the destination, bound as the depth-stencil, that writes as oDepth the depth
// it samples (res\DepthGrid.psh, depthCopy and depthCopyRAWZ), in both eyes; stencil is not copied. A copy from a plain
// surface into a stand-in cannot be made that way, a plain surface not being sampleable: it fails as the real call
// does, and the profile's DepthAssistDepthBuffer = 0 keeps that game's depth surfaces plain.

namespace
{
	volatile LONG g_loggedDepthCopyEmulated = 0;
	volatile LONG g_loggedDepthCopyRefused = 0;

	// To the debugger, and to wiz3D_Logs\\wiz3D_proxy.log next to the game (D9Log), where a tester's report comes from:
	// always for the once-only lines, with CollectDebugInformation for the state changes (several at every loading
	// screen).
	void LogLine(const char* line, bool toFile)
	{
		OutputDebugStringA(line);
		if (toFile)
			D9Log("%s", line);
	}

	void LogOnce(volatile LONG& logged, const char* line)
	{
		if (InterlockedExchange(&logged, 1) == 0)
			LogLine(line, true);
	}

	bool GetDepthSourceTag(IDirect3DSurface9* pSurf, DepthSourceTag& tag)
	{
		DWORD size = sizeof(tag);
		return SUCCEEDED(pSurf->GetPrivateData(DepthSourceTag_GUID, &tag, &size)) && size == sizeof(tag);
	}

	CComPtr<IWideSurfaceData> WideDataOf(IDirect3DSurface9* pSurf)
	{
		CComPtr<IWideSurfaceData> pWideData;
		DWORD size = sizeof(IUnknown*);
		if (FAILED(pSurf->GetPrivateData(__uuidof(IWideSurfaceData), (void*)&pWideData, &size)))
			pWideData.Release();
		return pWideData;
	}

	bool IsWholeSurface(CONST RECT* pRect, UINT width, UINT height)
	{
		return !pRect || (pRect->left == 0 && pRect->top == 0 && pRect->right == (LONG)width && pRect->bottom == (LONG)height);
	}

	// The copy's quad: position and one texture coordinate.
	struct DepthCopyVertex
	{
		float x, y, z, rhw;
		float u, v;
	};
	const DWORD kDepthCopyFVF = D3DFVF_XYZRHW | D3DFVF_TEX1;
}

bool CBaseStereoRenderer::StretchRectDepthSource(IDirect3DSurface9* pSourceSurface, CONST RECT* pSourceRect,
												 IDirect3DSurface9* pDestSurface, CONST RECT* pDestRect, HRESULT& hResult)
{
	if (!pSourceSurface || !pDestSurface || m_DepthReadback.liveSurfaces.Get() == 0)
		return false;
	// The game's own depth textures are texture levels to it as well: D3D9's own rules apply to their copies.
	DepthSourceTag srcTag, dstTag;
	const bool bSrc = GetDepthSourceTag(pSourceSurface, srcTag) && !srcTag.gameTexture;
	const bool bDst = GetDepthSourceTag(pDestSurface, dstTag) && !dstTag.gameTexture;
	if (!bSrc && !bDst)
		return false;

	hResult = D3DERR_INVALIDCALL;	// what D3D9 returns for a texture level on either side
	if (!bSrc)
	{
		DEBUG_TRACE1(_T("StretchRect into a depth source stand-in from a plain surface: D3DERR_INVALIDCALL\n"));
		LogOnce(g_loggedDepthCopyRefused, "[wiz3D] DX9 depth assist: the game copies depth (StretchRect) into a depth "
			"surface made sampleable for depth assist, which D3D9 cannot do, so that copy fails; if the game then shows "
			"missing or wrong occlusion, set DepthAssistDepthBuffer=0 in its profile.\n");
		return true;
	}

	// The rest of D3D9's rules for a depth copy, as the game sees the surfaces: a depth-stencil destination of the same
	// size, whole surfaces. Multisampling is refused as well: the draw would need a multisampled target to match.
	D3DSURFACE_DESC dest;
	if (pSourceSurface == pDestSurface || FAILED(pDestSurface->GetDesc(&dest)) ||
		!(dest.Usage & D3DUSAGE_DEPTHSTENCIL) || dest.MultiSampleType != D3DMULTISAMPLE_NONE)
		return true;
	UINT gameWidth = dest.Width, gameHeight = dest.Height;
	if (bDst)
	{
		gameWidth = dstTag.eyeWidth;
		gameHeight = dstTag.eyeHeight;
	}
	else if (CComPtr<IWideSurfaceData> pWideData = WideDataOf(pDestSurface))
	{
		gameWidth = pWideData->GetSize()->cx;
		gameHeight = pWideData->GetSize()->cy;
	}
	if (gameWidth != srcTag.eyeWidth || gameHeight != srcTag.eyeHeight ||
		!IsWholeSurface(pSourceRect, srcTag.eyeWidth, srcTag.eyeHeight) || !IsWholeSurface(pDestRect, gameWidth, gameHeight))
		return true;
	if (m_bInStateBlock || !m_pSavedState)	// the draw's state would be recorded, or could not be restored
		return true;

	LogOnce(g_loggedDepthCopyEmulated, "[wiz3D] DX9 depth assist: the game copies depth (StretchRect) from a depth "
		"surface made sampleable for depth assist; done as a depth-writing draw (depth only, stencil not copied).\n");
	DEBUG_TRACE1(_T("StretchRect from a depth source stand-in: copied by a depth-writing draw, stencil not copied\n"));
	hResult = CopyDepthByDraw(pSourceSurface, srcTag, pDestSurface, dest.Width, dest.Height) ? D3D_OK : D3DERR_INVALIDCALL;
	return true;
}

bool CBaseStereoRenderer::EnsureDepthCopyResources(bool bRawz, UINT width, UINT height)
{
	DepthReadback9& r = m_DepthReadback;
	HRESULT hResult = S_OK;
	CComPtr<IDirect3DPixelShader9>& pShader = bRawz ? r.pCopyRAWZ : r.pCopy;
	if (!pShader)
		NSCALL(m_Direct3DDevice.CreatePixelShader(bRawz ? (DWORD*)g_ps20_depthCopyRAWZ : (DWORD*)g_ps20_depthCopy, &pShader));
	if (!pShader)
		return false;
	if (!r.pCopyTarget || r.copyTargetWidth != width || r.copyTargetHeight != height)
	{
		r.pCopyTarget.Release();
		r.copyTargetWidth = r.copyTargetHeight = 0;
		// Colour writes are off: the NULL format, where the driver has it, takes no memory.
		if (FAILED(m_Direct3DDevice.CreateRenderTarget(width, height, (D3DFORMAT)MAKEFOURCC('N', 'U', 'L', 'L'),
				D3DMULTISAMPLE_NONE, 0, FALSE, &r.pCopyTarget, NULL)))
		{
			r.pCopyTarget.Release();
			NSCALL(m_Direct3DDevice.CreateRenderTarget(width, height, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE,
				&r.pCopyTarget, NULL));
		}
		if (!r.pCopyTarget)
			return false;
		r.copyTargetWidth = width;
		r.copyTargetHeight = height;
	}
	return true;
}

// The copy itself: pDestSurface (destWidth x destHeight as created: double height in the wide target) bound as the
// depth-stencil, a quad per eye over that eye's rows. Device state as ReduceDepthPass saves and restores it.
bool CBaseStereoRenderer::CopyDepthByDraw(IDirect3DSurface9* pSourceSurface, const DepthSourceTag& srcTag,
										  IDirect3DSurface9* pDestSurface, UINT destWidth, UINT destHeight)
{
	const bool bRawz = srcTag.textureFormat == FOURCC_RAWZ;
	CComPtr<IDirect3DTexture9> pSrcTex;
	if (FAILED(pSourceSurface->GetContainer(__uuidof(IDirect3DTexture9), (void**)&pSrcTex)) || !pSrcTex)
		return false;
	if (!EnsureDepthCopyResources(bRawz, destWidth, destHeight))
		return false;
	DepthReadback9& r = m_DepthReadback;

	// Each eye: the source texture and the row its eye starts at, the destination and the row its eye starts at.
	struct EyeCopy
	{
		CComPtr<IDirect3DTexture9>	pTex;
		float						srcTop;
		CComPtr<IDirect3DSurface9>	pDest;
		float						destTop;
	};
	EyeCopy eyes[2];
	int eyeCount = 0;
	eyes[0].pTex = pSrcTex;
	eyes[0].srcTop = 0.f;
	eyes[0].pDest = pDestSurface;
	eyes[0].destTop = 0.f;
	eyeCount = 1;
	if (srcTag.wide)
	{
		// One texture each, the right eye below the left (CreateDepthSourceSurface checked the stand-in's offset).
		CComPtr<IWideSurfaceData> pDestWide = WideDataOf(pDestSurface);
		if (pDestWide && pDestWide->GetOffset()->cy > 0 &&
			(UINT)pDestWide->GetOffset()->cy + srcTag.eyeHeight <= destHeight)
		{
			eyes[1].pTex = pSrcTex;
			eyes[1].srcTop = (float)srcTag.eyeHeight;
			eyes[1].pDest = pDestSurface;
			eyes[1].destTop = (float)pDestWide->GetOffset()->cy;
			eyeCount = 2;
		}
	}
	else
	{
		CComPtr<IDirect3DSurface9> pSrcRight, pDestRight;
		GetStereoObject(pSourceSurface, &pSrcRight);
		GetStereoObject(pDestSurface, &pDestRight);
		D3DSURFACE_DESC rightDesc;
		if (pSrcRight && pDestRight && SUCCEEDED(pDestRight->GetDesc(&rightDesc)) &&
			rightDesc.Width == destWidth && rightDesc.Height == destHeight &&
			rightDesc.MultiSampleType == D3DMULTISAMPLE_NONE &&
			SUCCEEDED(pSrcRight->GetContainer(__uuidof(IDirect3DTexture9), (void**)&eyes[1].pTex)) && eyes[1].pTex)
		{
			eyes[1].srcTop = 0.f;
			eyes[1].pDest = pDestRight;
			eyes[1].destTop = 0.f;
			eyeCount = 2;
		}
	}

	HRESULT hResult = S_OK;
	vbs* vb;
	CaptureAll(vb);
	UINT savedFreq0 = 1;
	NSCALL(m_Direct3DDevice.GetStreamSourceFreq(0, &savedFreq0));
	BoundSurfacesHold hold(m_RenderTarget, m_DepthStencil.m_pMainSurf);
	const bool bInScene = m_bRenderScene;
	if (!bInScene)
		NSCALL(m_Direct3DDevice.BeginScene());

	NSCALL(m_Direct3DDevice.SetRenderTarget(0, r.pCopyTarget));
	for (DWORD i = 1; i < m_dwNumSimultaneousRTs; i++)
		NSCALL(m_Direct3DDevice.SetRenderTarget(i, NULL));
	NSCALL(m_Direct3DDevice.SetVertexShader(NULL));
	NSCALL(m_Direct3DDevice.SetFVF(kDepthCopyFVF));
	NSCALL(m_Direct3DDevice.SetStreamSourceFreq(0, 1));
	NSCALL(m_Direct3DDevice.SetPixelShader(bRawz ? r.pCopyRAWZ : r.pCopy));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ZENABLE, D3DZB_TRUE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ZWRITEENABLE, TRUE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ZFUNC, D3DCMP_ALWAYS));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_DEPTHBIAS, 0));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SLOPESCALEDEPTHBIAS, 0));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_STENCILENABLE, FALSE));		// stencil is not copied
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_COLORWRITEENABLE, 0));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_ALPHATESTENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_FOGENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_FILLMODE, D3DFILL_SOLID));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_CLIPPLANEENABLE, 0));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_SRGBWRITEENABLE, FALSE));
	NSCALL(m_Direct3DDevice.SetRenderState(D3DRS_WRAP0, 0));
	NSCALL(m_Direct3DDevice.SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0));
	NSCALL(m_Direct3DDevice.SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MAXMIPLEVEL, 0));
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_MIPMAPLODBIAS, 0));	// also turns off ATI's Fetch4
	NSCALL(m_Direct3DDevice.SetSamplerState(0, D3DSAMP_SRGBTEXTURE, FALSE));
	// oDepth is clamped to the viewport's depth range on some hardware: the full one.
	D3DVIEWPORT9 viewport = { 0, 0, destWidth, destHeight, 0.f, 1.f };
	NSCALL(m_Direct3DDevice.SetViewport(&viewport));

	bool bOk = SUCCEEDED(hResult);
	const float w = (float)srcTag.eyeWidth, h = (float)srcTag.eyeHeight, texH = (float)srcTag.textureHeight;
	for (int eye = 0; bOk && eye < eyeCount; ++eye)
	{
		const EyeCopy& e = eyes[eye];
		// Corners on the destination's pixel edges, texel for pixel: each pixel centre samples its texel's centre.
		DepthCopyVertex vertex[4];
		for (int corner = 0; corner < 4; ++corner)
		{
			DepthCopyVertex& v = vertex[corner];
			v.x = ((corner & 1) ? w : 0.f) - 0.5f;
			v.y = e.destTop + ((corner & 2) ? h : 0.f) - 0.5f;
			v.z = 0.f;
			v.rhw = 1.f;
			v.u = (corner & 1) ? 1.f : 0.f;
			v.v = (e.srcTop + ((corner & 2) ? h : 0.f)) / texH;
		}
		NSCALL(m_Direct3DDevice.SetDepthStencilSurface(e.pDest));
		NSCALL(m_Direct3DDevice.SetTexture(0, e.pTex));
		NSCALL(m_Direct3DDevice.DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, vertex, sizeof(vertex[0])));
		bOk = SUCCEEDED(hResult);
	}
	NSCALL(m_Direct3DDevice.SetTexture(0, NULL));

	if (!bInScene)
		NSCALL(m_Direct3DDevice.EndScene());
	ApplyAll(vb);
	NSCALL(m_Direct3DDevice.SetStreamSourceFreq(0, savedFreq0));
	return bOk;
}

// ---------------------------------------------------------------------------------------------------------------
// The loops.

// Once per Present, before Present takes this frame's input and m_StereoFrame, so a value published here renders from
// the next frame's draws on. m_StereoFrame is still the frame just drawn.
void CBaseStereoRenderer::UpdateDepthAssist(CBaseSwapChain* pSwapChain)
{
	DepthAssistSC9& sc = pSwapChain->m_DepthAssist;
	DepthReadback9& r = m_DepthReadback;
	const ws::StereoFrame& frame = m_StereoFrame;
	const bool bPrimary = pSwapChain == GetBaseSC();
	LARGE_INTEGER now;
	QueryPerformanceCounter(&now);
	const float dt = m_nFreq.QuadPart ? float(pSwapChain->m_nFrameTimeDelta.QuadPart) / float(m_nFreq.QuadPart) : 0.f;
	const bool bStereo = m_Input.StereoActive && frame.active;
	const bool bNeeded = bStereo && (frame.depthAssist != DEPTH_ASSIST_OFF || m_Input.LaserSightEnable);

	// The newest new sample: the depth grid, else the correlator, else none (the loops hold their last values).
	float nearest = ws::kNoDepthSample;
	float aim = ws::kNoDepthSample;
	int source = 0;
	const bool bReadBack = bPrimary && HarvestDepthGrid();
	if (bReadBack)
	{
		const DepthSnapshot9& snapshot = r.harvested;
		if (snapshot.kind != sc.sampleKind)
		{
			// The convergence unit changed (DepthMapKind): nothing held in the loops is comparable any more.
			sc.ResetLoops();
			sc.sampleKind = snapshot.kind;
		}
		const ws::DepthGrid grid = ws::MakeDepthGrid(r.cells, ws::kDepthGridWidth, ws::kDepthGridHeight,
			ws::kDepthGridWidth, snapshot.skyInvW);
		const ws::FrameRect displayed = DisplayedFrameOf(pSwapChain);
		nearest = ws::NearestInvW(grid, displayed);
		// The left eye's buffer shows what is under the aim point displaced by its own disparity.
		const float estimate = sc.aim.have ? sc.aim.invW : ws::kNoDepthSample;
		aim = ws::AimInvW(grid, displayed, ws::EyeSampleOffset(snapshot.eyeSepLeft, snapshot.convergence, estimate),
			gInfo.LaserSightXCoordinate, gInfo.LaserSightYCoordinate);
		// The map is the one the reduction applied, already composed with the viewport depth range minZ..maxZ.
		sc.minConvergence = ws::ConvergenceFloorFromNearPlane(ws::NearPlaneInvW(snapshot.map, snapshot.minZ,
			snapshot.maxZ));
		sc.mapKind = snapshot.kind;
		source = 1;
	}
	if (sc.correlatorPending && pSwapChain->m_ShiftFinder.IsCalculationComplete())
	{
		// A result older than a depth sample read back in the same Present is dropped.
		sc.correlatorPending = false;
		if (!bReadBack && pSwapChain->m_ShiftFinder.IsCurrentShiftValid())
		{
			const float invW = ws::InvWFromDisparity((float)pSwapChain->m_ShiftFinder.GetCurrentShift(),
				ws::DisparityRightMinusLeft, sc.correlatorSeparation, sc.correlatorConvergence, sc.correlatorFrameWidth);
			if (ws::IsDepthSample(invW))
			{
				nearest = aim = invW;
				sc.minConvergence = 0.f;
				source = 2;
			}
		}
	}

	// Both loops every frame, the one not selected with enabled = false so it resets; neither writes the preset.
	const bool bAuto = bStereo && frame.depthAssist == DEPTH_ASSIST_AUTOCONVERGENCE;
	const bool bFocus = bStereo && frame.depthAssist == DEPTH_ASSIST_AUTOFOCUS;
	const bool bManualChanged = sc.haveLastManual && frame.convergenceManual != sc.lastManual;
	sc.lastManual = frame.convergenceManual;
	sc.haveLastManual = true;
	// The convergence floor of both loops: kConvergenceNearPlaneFloor times the near plane of the latest depth sample's
	// map, in its unit (2 on the synthetic map, whose near plane is 1); none after a correlator sample, which has no map.
	// Held between samples, as the loops hold their depths: a floor that came and went with the samples would pull the
	// target in and out on the frames between them.
	const float minConvergence = sc.minConvergence;
	const float autoConvergence = ws::UpdateAutoConvergence(sc.autoConvergence, bAuto, frame.separation,
		frame.convergenceManual, frame.budget, minConvergence, nearest, dt);
	const float focusConvergence = ws::UpdateAutofocus(sc.autofocus, bFocus, frame.separation, frame.convergenceManual,
		bManualChanged, aim, gInfo.ShiftSpeed, minConvergence, dt);
	ws::UpdateAimDepth(sc.aim, aim, m_StereoConvergence, dt);
	sc.target = bAuto ? sc.autoConvergence.target : (bFocus ? sc.autofocus.target : frame.convergenceManual);
	sc.applied = bAuto ? autoConvergence : (bFocus ? focusConvergence : frame.convergenceManual);
	if (bPrimary)
	{
		// 0 is "no assist value": also with no separation, so a value from before it went to 0 is not rendered with
		// for a frame when it comes back.
		if ((bAuto || bFocus) && frame.separation > 0.f && frame.convergenceManual > 0.f)
			ws::PublishAssistConvergence(sc.applied);
		else
			ws::PublishAssistConvergence(0.f);
	}

	// The next frame's sources. A snapshot needs a candidate surface and a free slot; arming looks at the depth surface
	// bound now, as nothing was watched while the frame was not armed.
	sc.kickCorrelator = false;
	if (bPrimary && bNeeded && r.liveSurfaces.Get() > 0 && !r.failed &&
		SecondsSince(r.lastArm, now, m_nFreq) >= kDepthSampleInterval)
	{
		for (int i = 0; i < DepthReadback9::kSlots; ++i)
			if (!r.slots[i].pending)
			{
				r.armed = true;
				r.writeSlot = i;
				r.lastArm = now;
				r.frameReason = dssNoScenePass;
				OnDepthStencilBound();
				break;
			}
	}
	if (bPrimary)
	{
		if (bNeeded && !r.wanted)
			r.wantedSince = now;
		r.wanted = bNeeded;
	}
	// The correlator: when the depth buffer has gone quiet (or has had no time to deliver since depth assist came on),
	// and for the legacy laser sight, which draws from its shift. Where its strips cannot be read back without stalling
	// the GPU (ShiftFinder9::CanSearchWithoutStall) it is not auto-convergence's fallback, only autofocus's and the laser
	// sight's, as before depth assist.
	const bool bDepthLive = bPrimary && SecondsSince(r.lastSample, now, m_nFreq) < kDepthLiveSeconds;
	const bool bDepthStarting = bPrimary && r.liveSurfaces.Get() > 0 && !r.failed &&
		SecondsSince(r.wantedSince, now, m_nFreq) < kDepthLiveSeconds;
	const bool bLegacySight = m_Input.LaserSightEnable && m_LaserSight.IsLoaded();
	ShiftFinder9& finder = pSwapChain->m_ShiftFinder;
	const bool bCorrelatorOff = finder.IsInitializedSuccessfully() && !finder.CanSearchWithoutStall() &&
		!bFocus && !m_Input.LaserSightEnable;
	if (bNeeded && !bReadBack && (!(bDepthLive || bDepthStarting) || bLegacySight) && !bCorrelatorOff &&
		!sc.correlatorPending && finder.IsInitializedSuccessfully() && finder.IsIdle() &&
		SecondsSince(sc.lastCorrelatorKick, now, m_nFreq) >= kDepthSampleInterval)
	{
		sc.kickCorrelator = true;
		sc.lastCorrelatorKick = now;
		sc.correlatorSeparation = frame.separation;
		sc.correlatorConvergence = m_StereoConvergence;
		sc.correlatorFrameWidth = EyeGeometryOf(pSwapChain, true).frameWidth;
	}

	// Telemetry.
	if (source)
	{
		sc.source = source;
		sc.lastSampleTime = now;
		sc.nearestInvW = nearest;
		sc.aimInvW = aim;
		++sc.samplesThisSecond;
	}
	const double second = SecondsSince(sc.secondStart, now, m_nFreq);
	if (second >= 1.0)
	{
		sc.sampleRate = sc.secondStart.QuadPart ? float(sc.samplesThisSecond / second) : 0.f;
		sc.samplesThisSecond = 0;
		sc.secondStart = now;
	}
	if (bPrimary)
	{
		const int shownSource = SecondsSince(sc.lastSampleTime, now, m_nFreq) < kSourceShownSeconds ? sc.source : 0;
		const int status = !bNeeded ? -1 : (r.failed ? (int)dssResources :
			(r.liveSurfaces.Get() == 0 ? r.createStatus : (bDepthLive ? (int)dssReading : r.frameStatus)));
		const bool bShowCorrelatorOff = bNeeded && bCorrelatorOff;
		if (shownSource != sc.loggedSource || status != sc.loggedStatus || bShowCorrelatorOff != sc.loggedCorrelatorOff)
		{
			char line[320];
			if (status < 0)
				_snprintf_s(line, _TRUNCATE, "[wiz3D] DX9 depth assist: idle (off, or stereo off)\n");
			else
				_snprintf_s(line, _TRUNCATE, "[wiz3D] DX9 depth assist: %s, source %s, depth buffer: %s%s\n",
					DepthAssistModeName(frame.depthAssist), DepthSampleSourceName(shownSource), DepthSourceStatusName(status),
					bShowCorrelatorOff ? ", correlator: off (no event queries on a device without D3DCREATE_MULTITHREADED: "
					"reading its strips back would stall the GPU)" : "");
			LogLine(line, gInfo.CollectDebugInformation != 0);
			sc.loggedSource = shownSource;
			sc.loggedStatus = status;
			sc.loggedCorrelatorOff = bShowCorrelatorOff;
		}
		// With CollectDebugInformation: the debug page's depth-assist text every kStatusLogSeconds while it is needed.
		if (gInfo.CollectDebugInformation && bNeeded && SecondsSince(sc.lastStatusLog, now, m_nFreq) >= kStatusLogSeconds)
		{
			sc.lastStatusLog = now;
			char text[768];
			FormatDepthAssistDebug(pSwapChain, text, sizeof(text));
			for (char* c = text; *c; ++c)
				if (*c == '\n')
					*c = c[1] ? '|' : ' ';
			D9Log("[wiz3D] DX9 depth assist status: %s (separation %.4g, budget %.4g)\n", text, frame.separation, frame.budget);
		}
	}
}

void CBaseStereoRenderer::FormatDepthAssistDebug(CBaseSwapChain* pSwapChain, char* text, size_t size)
{
	const DepthAssistSC9& sc = pSwapChain->m_DepthAssist;
	const DepthReadback9& r = m_DepthReadback;
	LARGE_INTEGER now;
	QueryPerformanceCounter(&now);
	const int source = SecondsSince(sc.lastSampleTime, now, m_nFreq) < kSourceShownSeconds ? sc.source : 0;
	const int status = r.failed ? (int)dssResources :
		(r.liveSurfaces.Get() == 0 ? r.createStatus : (SecondsSince(r.lastSample, now, m_nFreq) < kDepthLiveSeconds ?
		(int)dssReading : r.frameStatus));
	ShiftFinder9& finder = pSwapChain->m_ShiftFinder;
	const bool bCorrelatorOff = finder.IsInitializedSuccessfully() && !finder.CanSearchWithoutStall() &&
		m_StereoFrame.depthAssist != DEPTH_ASSIST_AUTOFOCUS && !m_Input.LaserSightEnable;
	char map[96];
	if (sc.mapKind == wiz3d::stereo::dx9::DepthMapSynthetic)
		_snprintf_s(map, _TRUNCATE, "synthetic (near-plane units), invW = %.6g + %.6g d", r.harvested.map.a, r.harvested.map.b);
	else if (sc.mapKind == wiz3d::stereo::dx9::DepthMapGame)
		_snprintf_s(map, _TRUNCATE, "game projection (clip w units), invW = %.6g + %.6g d", r.harvested.map.a, r.harvested.map.b);
	else
		_snprintf_s(map, _TRUNCATE, "none yet");
	char nearest[32], aim[32], aimSmoothed[32];
	FormatDistance(nearest, sizeof(nearest), sc.nearestInvW);
	FormatDistance(aim, sizeof(aim), sc.aimInvW);
	FormatDistance(aimSmoothed, sizeof(aimSmoothed), ws::AimDepthInvW(sc.aim, m_StereoConvergence));
	_snprintf_s(text, size, _TRUNCATE,
		"Depth assist: %s, source %s (depth buffer: %s, %d surfaces)%s\n"
		"Depth map: %s\n"
		"Nearest %s, aim %s (sight at %s), in convergence units\n"
		"Convergence: target %.4g, applied %.4g, manual %.4g\n"
		"Samples %.1f/s\n",
		DepthAssistModeName(m_StereoFrame.depthAssist), DepthSampleSourceName(source), DepthSourceStatusName(status),
		(int)r.liveSurfaces.Get(), bCorrelatorOff ? "\nCorrelator: off (no event queries, single-threaded device)" : "",
		map, nearest, aim, aimSmoothed, sc.target, sc.applied, m_StereoFrame.convergenceManual, sc.sampleRate);
}

// ---------------------------------------------------------------------------------------------------------------
// The laser sight, drawn into each eye's image before composition at the shift the world has at the aim depth; on
// the screen plane until there is a sample. DrawInfo calls it with the back buffers bound.
void CBaseStereoRenderer::DrawLaserSight(CBaseSwapChain* pSwapChain, bool bStereoOn, bool bWideSBS)
{
	if (!gInfo.Input.LaserSightEnable)
		return;
	if (!m_pLaserSight)
		m_pLaserSight = new wiz3d::LaserSightRenderer9();
	if (!m_pLaserSight || !m_pLaserSight->Init(m_Direct3DDevice))
		return;

	// The cameras the frame just presented was drawn with.
	const float convergence = m_StereoConvergence;
	const float invW = ws::AimDepthInvW(pSwapChain->m_DepthAssist.aim, convergence);
	const ws::EyeMode mode = (ws::EyeMode)gInfo.SeparationMode;
	const bool bShift = m_Input.StereoActive != 0;
	const float eLeft = bShift ? m_StereoCamera.GetCamera(VIEWINDEX_LEFT).Separation : 0.f;
	const float eRight = bShift ? m_StereoCamera.GetCamera(VIEWINDEX_RIGHT).Separation : 0.f;
	const float aimX = gInfo.LaserSightXCoordinate;
	const float aimY = gInfo.LaserSightYCoordinate;
	float x, y;
	if (bWideSBS)
	{
		// One render target holds both eyes (the wide target, left on top): each at its own view rect.
		wsd::OverlayCentre(EyeGeometryOf(pSwapChain, true), eLeft, convergence, invW, mode, aimX, aimY, x, y);
		m_pLaserSight->Render(m_Direct3DDevice, x, y);
		wsd::OverlayCentre(EyeGeometryOf(pSwapChain, false), eRight, convergence, invW, mode, aimX, aimY, x, y);
		m_pLaserSight->Render(m_Direct3DDevice, x, y);
	}
	else if (bStereoOn)
	{
		SetStereoRenderTarget<VIEWINDEX_RIGHT>();
		wsd::OverlayCentre(EyeGeometryOf(pSwapChain, false), eRight, convergence, invW, mode, aimX, aimY, x, y);
		m_pLaserSight->Render(m_Direct3DDevice, x, y);
		SetStereoRenderTarget<VIEWINDEX_LEFT>();
		wsd::OverlayCentre(EyeGeometryOf(pSwapChain, true), eLeft, convergence, invW, mode, aimX, aimY, x, y);
		m_pLaserSight->Render(m_Direct3DDevice, x, y);
	}
	else
	{
		wsd::OverlayCentre(EyeGeometryOf(pSwapChain, true), eLeft, convergence, invW, mode, aimX, aimY, x, y);
		m_pLaserSight->Render(m_Direct3DDevice, x, y);
	}
}

// A sampleable depth texture the game created itself, of the presented size and a stereo pair or wide: the scene's
// depth buffer of a game that samples its depth (Fable III's INTZ). It needs no stand-in: its level 0, the surface the
// game binds, is tagged and counted as a depth source as a stand-in is.
void CBaseStereoRenderer::TagGameDepthTexture(IDirect3DTexture9* pTex, UINT Width, UINT Height, D3DFORMAT Format)
{
	if (!pTex || m_bCreatingDepthSource || !gInfo.DepthAssistDepthBuffer || !IsPresentedDepthSize(Width, Height))
		return;
	if (Format != FOURCC_INTZ && Format != FOURCC_DF24 && Format != FOURCC_DF16 && Format != FOURCC_RAWZ)
		return;
	CComPtr<IDirect3DSurface9> pSurf;
	if (FAILED(pTex->GetSurfaceLevel(0, &pSurf)) || !pSurf)
		return;

	DepthSourceTag tag;
	ZeroMemory(&tag, sizeof(tag));
	tag.originalFormat = Format;
	tag.textureFormat = Format;
	tag.eyeWidth = Width;
	tag.eyeHeight = Height;
	tag.gameTexture = TRUE;
	bool bStereo = false;
	CComPtr<IWideSurfaceData> pWideData;
	DWORD size = sizeof(IUnknown*);
	if (SUCCEEDED(pSurf->GetPrivateData(__uuidof(IWideSurfaceData), (void*)&pWideData, &size)) && pWideData)
	{
		D3DSURFACE_DESC desc;
		const SIZE* pOffset = pWideData->GetOffset();
		bStereo = SUCCEEDED(pSurf->GetDesc(&desc)) && pOffset->cx == 0 && pOffset->cy == (LONG)Height &&
			desc.Width == Width && desc.Height == HEIGHTMUL * Height;
		tag.wide = TRUE;
		tag.textureHeight = desc.Height;
	}
	else
	{
		CComPtr<IDirect3DSurface9> pRight;
		GetStereoObject(pSurf, &pRight);
		bStereo = pRight != NULL;
		tag.wide = FALSE;
		tag.textureHeight = Height;
	}
	if (!bStereo || FAILED(pSurf->SetPrivateData(DepthSourceTag_GUID, &tag, sizeof(tag), 0)) ||
		FAILED(m_DepthReadback.liveSurfaces.Track(pSurf)))
		return;
	static LONG s_logged = 0;
	if (InterlockedIncrement(&s_logged) <= 4)
		D9Log("[wiz3D] DX9 depth assist: reading the game's own depth texture %ux%u (%s)\n", Width, Height,
			tag.wide ? "wide" : "stereo pair");
}

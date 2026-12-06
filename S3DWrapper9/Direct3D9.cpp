/* IZ3D_FILE: $Id$ 
*
* Project : iZ3D Stereo Driver
* Copyright (C) iZ3D Inc. 2002 - 2010
*
* $Author$
* $Revision$
* $Date$
* $LastChangedBy$
* $URL$
*/
#include "stdafx.h"
#include "Direct3D9.h"
#include "StereoRenderer.h"
#include "WideStereoRenderer.h"
#include "Trace.h"
#include "..\S3DAPI\ReadData.h"
#include "..\S3DAPI\VulkanImplicitLayer.h"
#include "ProxyDirect9-inl.h"
#include "ProxyDirect9_Hook.h"
#include "CommandDumper.h"

CDirect3D9::~CDirect3D9()
{
	D9Log("~CDirect3D9: wrapper=%p real=%p\n", (void*)this, (void*)m_Direct3D9.GetReal());
	if(gInfo.RouterType == ROUTER_TYPE_HOOK)
	{
		UnHookIDirect3D9All();
		DEBUG_MESSAGE(_T("Count of hooked functions after IDirect3D9 wrapper realising - %d\n"), g_UniqueHooks.size());
	}
	g_pDirectWrapperList.RemoveWrapper(this);
}

#pragma optimize( "y", off ) // for Steam Community

STDMETHODIMP CDirect3D9::QueryInterface(REFIID riid, void** ppvObj)
{
	if(CalledFromApp())
	{
		if( ppvObj == NULL )
			return E_POINTER;

		if(InlineIsEqualGUID(riid, IID_IUnknown))
		{
			this->AddRef();
			* ppvObj = this;
			return S_OK;
		}
		if(InlineIsEqualGUID(riid, IID_IDirect3D9))
		{
			this->AddRef();
			* ppvObj = this;
			return S_OK;
		}
		// Claim IDirect3D9Ex with `this` whenever the underlying real object
		// supports it — not only in EXMODE_EX. On Vista+ the d3d9.dll singleton
		// always implements IDirect3D9Ex, so games QI'ing for Ex after a plain
		// Direct3DCreate9 would otherwise get back an unwrapped real pointer
		// (the dominant bypass surfaced by the GRFS DX9 crash logs). Returning
		// `this` keeps every caller routed through our wrapper. We probe the
		// real interface so behaviour stays correct on pre-Vista d3d9.dll
		// (where Ex isn't implemented) — pass the real E_NOINTERFACE through.
		if(InlineIsEqualGUID(riid, IID_IDirect3D9Ex))
		{
			CComPtr<IDirect3D9Ex> probe;
			HRESULT hrProbe = m_Direct3D9.GetReal()->QueryInterface(IID_IDirect3D9Ex, (void**)&probe);
			if (SUCCEEDED(hrProbe) && probe)
			{
				this->AddRef();
				*ppvObj = (IDirect3D9Ex*)this;
				return S_OK;
			}
			*ppvObj = NULL;
			return hrProbe;
		}
	}
	// Unknown IID — log it so we can spot QI bypasses the way the DX11
	// wrapper does. We still forward to the real D3D9 here for compatibility
	// (refusing E_NOINTERFACE would risk regressions like commits bee6bf68 /
	// 484ad527 hit on the DX11 stack). Future iteration: extend coverage to
	// any IID the test corpus actually exercises.
	HRESULT hr = m_Direct3D9.QueryInterface(riid, ppvObj);
	char iidName[64];
	FormatD9IID(riid, iidName, sizeof(iidName));
	static int s_logged = 0;
	if (s_logged < 16)
	{
		D9Log("  CDirect3D9::QI(%s) wrapper=%p hr=0x%08lX outIface=%p -- bypass risk\n",
			iidName, (void*)this, hr, ppvObj ? *ppvObj : NULL);
		++s_logged;
	}
	return hr;
}

STDMETHODIMP_(ULONG) CDirect3D9::AddRef()
{
	return InterlockedIncrement(& m_RefCount);
}

STDMETHODIMP_(ULONG) CDirect3D9::Release()
{
	ULONG refCount = InterlockedDecrement(& m_RefCount);
	if(refCount == 0)
		delete this;
	return refCount;
}

#pragma optimize( "y", on )

void CDirect3D9::DoInitialize(IDirect3D9* pReal, PROXY_EXMODE exMode)
{
	m_Direct3D9.setExMode(exMode);

	//--- Steam perhaps hooks Direct3DCreate9(), we MUST use QueryInterface for getting original IDirect3D9 ---
	if(exMode == EXMODE_NONE)
	{
		CComPtr<IDirect3D9> pReal_Original;
		pReal->QueryInterface(IID_IDirect3D9, (void**)&pReal_Original);
		m_Direct3D9.initialize(pReal_Original);

		// Populate IDirect3D9Ex-only slots (CreateDeviceEx / GetAdapterLUID /
		// GetAdapterModeCountEx / EnumAdapterModesEx / GetAdapterDisplayModeEx)
		// even though the game called plain Direct3DCreate9. Required because
		// CDirect3D9::QueryInterface(IID_IDirect3D9Ex) now (0.2.4) returns
		// `this` whenever the real supports Ex, so any subsequent Ex method
		// call on the wrapper dispatches through CALLORIGINALEX → m_fpOriginal
		// slot N where N ≥ MAX_METHODS. Without this patch those slots are
		// NULL → EIP=0 crash. Surfaced by GRFS DX9, where the 5th Create9
		// probe escalates to an Ex method that fell off this cliff.
		CComPtr<IDirect3D9Ex> pRealEx;
		HRESULT hrEx = pReal->QueryInterface(IID_IDirect3D9Ex, (void**)&pRealEx);
		if (SUCCEEDED(hrEx) && pRealEx)
			m_Direct3D9.patchExSlotsFromEx(pRealEx);
		m_Direct3D9.dumpFunctionPointerTable("DoInitialize EXMODE_NONE");
	}
	else
	{
		CComPtr<IDirect3D9Ex> pRealEx_Original;
		pReal->QueryInterface(IID_IDirect3D9Ex, (void**)&pRealEx_Original);
		m_Direct3D9.initialize(pRealEx_Original);
		m_Direct3D9.dumpFunctionPointerTable("DoInitialize EX");
	}

	g_pDirectWrapperList.AddWrapper(m_Direct3D9.GetReal(), this);
	if(gInfo.RouterType == ROUTER_TYPE_HOOK)
		HookIDirect3D9All();
}

void CDirect3D9::PrepareDevice( UINT Adapter )
{
	D3DADAPTER_IDENTIFIER9 ident;
	if (SUCCEEDED(m_Direct3D9.GetAdapterIdentifier(GetAdapterNumber(Adapter), 0, &ident)) && GINFO_DEBUG)
	{    
		DEBUG_MESSAGE(_T("Adapter info\n"));
		DEBUG_MESSAGE(_T("Driver: %S\n"), ident.Driver);
		DEBUG_MESSAGE(_T("Description: %S\n"), ident.Description);
		DEBUG_MESSAGE(_T("Device name: %S\n"), ident.DeviceName);
		DEBUG_MESSAGE(_T("Driver version: %d.%d.%d.%d\n"), 
			HIWORD(ident.DriverVersion.HighPart),	LOWORD(ident.DriverVersion.HighPart), 
			HIWORD(ident.DriverVersion.LowPart),	LOWORD(ident.DriverVersion.LowPart));
		DEBUG_MESSAGE(_T("VendorId: 0x%X\n"), ident.VendorId);
		DEBUG_MESSAGE(_T("DeviceId: 0x%X\n"), ident.DeviceId);
		DEBUG_MESSAGE(_T("SubSysId: 0x%X\n"), ident.SubSysId);
		DEBUG_MESSAGE(_T("Revision: 0x%X\n"), ident.Revision);
	}

	ReadCurrentProfile(ident.VendorId);

	// 0.5.1: when the Vulkan layer JSON ships alongside this wrapper (the
	// full release-zip tree, or the user dropped Stereo-Injector/Vulkan/
	// into a game that also uses DX9), register wiz3D as a per-user Vulkan
	// implicit layer so the user's next Vulkan-side game "just works"
	// without a vulkan-1.dll proxy or launch script. Harmless no-op if
	// the JSON isn't found next to the wrapper. Only runs when the DX9
	// side matched a profile, so random DX9 apps never auto-register.
	if (gInfo.EnableAutoImplicitLayer &&
		(gInfo.bMatchedInBase || gInfo.bMatchedInUser) &&
		!IsVulkanImplicitLayerRegistered())
	{
		if (EnsureVulkanImplicitLayerRegistered())
			DEBUG_MESSAGE(_T("wiz3D: registered Vulkan implicit layer under HKCU (future Vulkan apps pick up stereo automatically)\n"));
	}
}

HMODULE CDirect3D9::GetCallingModule( LPCVOID pCaller )
{
	HMODULE hModule = NULL;
	MEMORY_BASIC_INFORMATION mbi;
	if ( VirtualQuery(pCaller, &mbi, sizeof(MEMORY_BASIC_INFORMATION)) == sizeof(MEMORY_BASIC_INFORMATION) )
	{
		// the allocation base is the beginning of a PE file 
		hModule = (HMODULE) mbi.AllocationBase;
	}
	return hModule;
}

STDMETHODIMP CDirect3D9::CreateDevice( UINT Adapter, D3DDEVTYPE DeviceType, HWND hFocusWindow, DWORD BehaviorFlags, D3DPRESENT_PARAMETERS* pPresentationParameters, IDirect3DDevice9** ppReturnedDeviceInterface )
{
	// Always-on first-call log so a user wiz3D_proxy.log says whether the
	// game actually reached CreateDevice through our wrapper (parity with
	// CreateDeviceEx below). FINAL_RELEASE builds strip the DEBUG_MESSAGE
	// path downstream, so without this line the log leaves us blind about
	// whether rendering even started. Issue #38 diagnostic hook.
	static volatile LONG s_firstCreateDevice = 0;
	if (InterlockedCompareExchange(&s_firstCreateDevice, 1, 0) == 0)
		D9Log("  CDirect3D9::CreateDevice first call wrapper=%p Adapter=%u DevType=%d BehaviorFlags=0x%08lX hFocus=%p\n",
			(void*)this, (unsigned)Adapter, (int)DeviceType, (unsigned long)BehaviorFlags, (void*)hFocusWindow);
	HRESULT hResult = S_OK;
	if (gInfo.UseMonoDeviceWrapper)
	{
		CMonoRenderer *pCMonoRenderer = DNew CMonoRenderer();
		CComPtr<IDirect3DDevice9> pMonoRenderer = pCMonoRenderer;
		NSCALL_TRACE1(pCMonoRenderer->Initialize(
			this, m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), DeviceType,
			hFocusWindow, BehaviorFlags, pPresentationParameters),
			DEBUG_MESSAGE(_T("Initialize(pRealDirect3D9 = %p, Adapter = %d, DeviceType = %s, ")
			_T("hFocusWindow = %p, BehaviorFlags = %s, pPresentationParameters = %s)"),
			m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), GetDeviceTypeString(DeviceType),
			hFocusWindow, GetBehaviorFlagsString(BehaviorFlags), 
			GetPresentationParametersString(pPresentationParameters)));
		if(FAILED(hResult))
		{
			*ppReturnedDeviceInterface = 0;
			return hResult;
		}
		IDirect3DDevice9 *pReturnedDeviceInterface = *ppReturnedDeviceInterface;
		{
			DUMP_CMD_ALL(CreateDevice,Adapter,DeviceType,hFocusWindow,BehaviorFlags,pPresentationParameters,pReturnedDeviceInterface);
		}
		NSCALL(pMonoRenderer.QueryInterface(ppReturnedDeviceInterface));
		return hResult;
	}

	// if add D3DDEVTYPE_REF Steam Community crash on some apps
	if(DeviceType == D3DDEVTYPE_NULLREF || DeviceType == D3DDEVTYPE_SW)
	{
		DEBUG_MESSAGE(_T("Skipping D3DDEVTYPE_NULLREF & D3DDEVTYPE_REF device.\n"));
		return m_Direct3D9.CreateDevice(GetAdapterNumber(Adapter), DeviceType, hFocusWindow,
			BehaviorFlags, pPresentationParameters, ppReturnedDeviceInterface);
	}

	PrepareDevice(Adapter);
	HMODULE hCallingModule = GetCallingModule((LPCVOID)g_CallingModule);
	UINT D3DVersion = 9;
	if (hCallingModule)
	{
#ifndef FINAL_RELEASE
		TCHAR moduleName[MAX_PATH];
		GetModuleFileName(hCallingModule, moduleName, sizeof(moduleName));
		DEBUG_MESSAGE(_T("Calling Module: %s\n"), moduleName);
#endif

		if (hCallingModule == GetModuleHandle(_T("S3DWrapperD3D8.dll")))
			D3DVersion = 8;
		else if (hCallingModule == GetModuleHandle(_T("S3DWrapperD3D7.dll")))
			D3DVersion = 7;
	}

	CComPtr<IDirect3DDevice9> pStereoRenderer;
	if (!gInfo.WideRenderTarget) {
		pStereoRenderer = DNew CStereoRenderer();
	} else {
		pStereoRenderer = DNew CWideStereoRenderer();
	}
	NSPTR(pStereoRenderer);
	CBaseStereoRenderer *pCStereoRenderer;
	pCStereoRenderer = (CBaseStereoRenderer *)(IDirect3DDevice9 *)pStereoRenderer;
	
	NSCALL_TRACE1(pCStereoRenderer->Initialize(
		this, m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), DeviceType,
		hFocusWindow, BehaviorFlags, pPresentationParameters),
		DEBUG_MESSAGE(_T("Initialize(pRealDirect3D9 = %p, Adapter = %d, DeviceType = %s, ")
		_T("hFocusWindow = %p, BehaviorFlags = %s, pPresentationParameters = %s)"),
		m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), GetDeviceTypeString(DeviceType),
		hFocusWindow, GetBehaviorFlagsString(BehaviorFlags), 
		GetPresentationParametersString(pPresentationParameters)));
	if(FAILED(hResult))
	{
		*ppReturnedDeviceInterface = 0;
		return hResult;
	}
	if(gInfo.RouterType == ROUTER_TYPE_HOOK)
	{
		pCStereoRenderer->AddRef();
		*ppReturnedDeviceInterface = pCStereoRenderer->m_Direct3DDevice.GetReal();
	}
	else
	{
		NSCALL(pStereoRenderer.QueryInterface(ppReturnedDeviceInterface));
	}
	pCStereoRenderer->SetDirect3DVersion(D3DVersion);

	IDirect3DDevice9 *pReturnedDeviceInterface = *ppReturnedDeviceInterface;
	{
		DUMP_CMD_ALL(CreateDevice,Adapter,DeviceType,hFocusWindow,BehaviorFlags,pPresentationParameters,pReturnedDeviceInterface);
	}	
#ifndef FINAL_RELEASE	
	for(DWORD RenderTargetIndex = 0;RenderTargetIndex < 4;RenderTargetIndex++)
	{
		CComPtr<IDirect3DSurface9> pRenderTarget;
		if (SUCCEEDED(pReturnedDeviceInterface->GetRenderTarget(RenderTargetIndex,&pRenderTarget)))
		{
			if (pRenderTarget)
			{
				DUMP_CMD_ALL(GetRenderTarget,RenderTargetIndex,pRenderTarget);
			}
		}
	}

	CComPtr<IDirect3DSurface9> pZStencilSurface;
	if (SUCCEEDED(pReturnedDeviceInterface->GetDepthStencilSurface(&pZStencilSurface)))
	{
		if (pZStencilSurface)
		{
			DUMP_CMD_ALL(GetDepthStencilSurface,pZStencilSurface);
		}
	}
#endif // FINAL_RELEASE
	
	return hResult;
}

STDMETHODIMP_(UINT) CDirect3D9::GetAdapterModeCountEx(UINT Adapter, CONST D3DDISPLAYMODEFILTER* pFilter)
{
	static volatile LONG s_first = 0;
	if (InterlockedCompareExchange(&s_first, 1, 0) == 0)
		D9Log("  CDirect3D9::GetAdapterModeCountEx first call wrapper=%p\n", (void*)this);
	return m_Direct3D9.GetAdapterModeCountEx(GetAdapterNumber(Adapter), pFilter);
}

STDMETHODIMP CDirect3D9::EnumAdapterModesEx(UINT Adapter, CONST D3DDISPLAYMODEFILTER* pFilter, UINT Mode, D3DDISPLAYMODEEX* pMode)
{
	static volatile LONG s_first = 0;
	if (InterlockedCompareExchange(&s_first, 1, 0) == 0)
		D9Log("  CDirect3D9::EnumAdapterModesEx first call wrapper=%p\n", (void*)this);
	return m_Direct3D9.EnumAdapterModesEx(GetAdapterNumber(Adapter), pFilter, Mode, pMode);
}

STDMETHODIMP CDirect3D9::GetAdapterDisplayModeEx(UINT Adapter, D3DDISPLAYMODEEX* pMode, D3DDISPLAYROTATION* pRotation)
{
	static volatile LONG s_first = 0;
	if (InterlockedCompareExchange(&s_first, 1, 0) == 0)
		D9Log("  CDirect3D9::GetAdapterDisplayModeEx first call wrapper=%p\n", (void*)this);
	return m_Direct3D9.GetAdapterDisplayModeEx(GetAdapterNumber(Adapter), pMode, pRotation);
}

STDMETHODIMP CDirect3D9::GetAdapterLUID(UINT Adapter, LUID* pLUID)
{
	static volatile LONG s_first = 0;
	if (InterlockedCompareExchange(&s_first, 1, 0) == 0)
		D9Log("  CDirect3D9::GetAdapterLUID first call wrapper=%p\n", (void*)this);
	return m_Direct3D9.GetAdapterLUID(GetAdapterNumber(Adapter), pLUID);
}

STDMETHODIMP CDirect3D9::CreateDeviceEx( UINT Adapter,D3DDEVTYPE DeviceType,HWND hFocusWindow,DWORD BehaviorFlags, D3DPRESENT_PARAMETERS* pPresentationParameters,D3DDISPLAYMODEEX* pFullscreenDisplayMode, IDirect3DDevice9Ex** ppReturnedDeviceInterface )
{
	// Suspect path for the GRFS 5th-Create9 crash — first-call logged so we
	// can confirm whether the game escalates to CreateDeviceEx after the
	// initial 4 plain CreateDevice probes fail. With the patchExSlotsFromEx
	// fix in DoInitialize the dispatch should now be safe regardless.
	static volatile LONG s_first = 0;
	if (InterlockedCompareExchange(&s_first, 1, 0) == 0)
		D9Log("  CDirect3D9::CreateDeviceEx first call wrapper=%p Adapter=%u DevType=%d\n",
			(void*)this, (unsigned)Adapter, (int)DeviceType);
	HRESULT hResult = S_OK;
	if (gInfo.UseMonoDeviceWrapper)
	{
		CMonoRenderer *pCMonoRenderer = DNew CMonoRenderer();
		 CComPtr<IDirect3DDevice9Ex> pMonoRenderer = pCMonoRenderer;
		NSCALL_TRACE1(pCMonoRenderer->InitializeEx(
			this, (IDirect3D9Ex*)m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), DeviceType,
			hFocusWindow, BehaviorFlags, pPresentationParameters, pFullscreenDisplayMode),
			DEBUG_MESSAGE(_T("InitializeEx(pRealDirect3D9 = %p, Adapter = %d, DeviceType = %s, ")
			_T("hFocusWindow = %p, BehaviorFlags = %s, pPresentationParameters = %s, pFullscreenDisplayMode = %p)"),
			m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), GetDeviceTypeString(DeviceType),
			hFocusWindow, GetBehaviorFlagsString(BehaviorFlags), 
			GetPresentationParametersString(pPresentationParameters), pFullscreenDisplayMode));
		if(FAILED(hResult))
		{
			*ppReturnedDeviceInterface = 0;
			return hResult;
		}
		IDirect3DDevice9 *pReturnedDeviceInterface = *ppReturnedDeviceInterface;
		{
			DUMP_CMD_ALL(CreateDeviceEx,Adapter,DeviceType,hFocusWindow,BehaviorFlags,pPresentationParameters,pFullscreenDisplayMode,pReturnedDeviceInterface);
		}
		NSCALL(pMonoRenderer.QueryInterface(ppReturnedDeviceInterface));
		return hResult;
	}

	// if add D3DDEVTYPE_REF Steam Community crash on some apps
	if(DeviceType == D3DDEVTYPE_NULLREF || DeviceType == D3DDEVTYPE_SW)
	{
		DEBUG_MESSAGE(_T("Skipping D3DDEVTYPE_NULLREF & D3DDEVTYPE_REF device.\n"));
		return m_Direct3D9.CreateDeviceEx(GetAdapterNumber(Adapter), DeviceType, hFocusWindow,
			BehaviorFlags, pPresentationParameters, pFullscreenDisplayMode, ppReturnedDeviceInterface);
	}

	PrepareDevice(Adapter);
	HMODULE hCallingModule = GetCallingModule((LPCVOID)g_CallingModule);
	UINT D3DVersion = 9;
	if (hCallingModule)
	{
		TCHAR moduleName[MAX_PATH];
		GetModuleFileName(hCallingModule, moduleName, sizeof(moduleName));
		DEBUG_MESSAGE(_T("Calling Module: %s\n"), moduleName);

		if (hCallingModule == GetModuleHandle(_T("S3DWrapperD3D8.dll")))
			D3DVersion = 8;
		else if (hCallingModule == GetModuleHandle(_T("S3DWrapperD3D7.dll")))
			D3DVersion = 7;
	}

	CComPtr<IDirect3DDevice9Ex> pStereoRenderer;
	if (!gInfo.WideRenderTarget) {
		pStereoRenderer = DNew CStereoRenderer();
	} else {
		pStereoRenderer = DNew CWideStereoRenderer();
	}
	NSPTR(pStereoRenderer);
	CBaseStereoRenderer *pCStereoRenderer;
	pCStereoRenderer = (CBaseStereoRenderer *)(IDirect3DDevice9Ex *)pStereoRenderer;
	NSCALL_TRACE1(pCStereoRenderer->InitializeEx(
		this, (IDirect3D9Ex*)m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), DeviceType,
		hFocusWindow, BehaviorFlags, pPresentationParameters, pFullscreenDisplayMode),
		DEBUG_MESSAGE(_T("InitializeEx(pRealDirect3D9 = %p, Adapter = %d, DeviceType = %s, ")
		_T("hFocusWindow = %p, BehaviorFlags = %s, pPresentationParameters = %s, pFullscreenDisplayMode = %p)"),
		m_Direct3D9.GetReal(), GetAdapterNumber(Adapter), GetDeviceTypeString(DeviceType),
		hFocusWindow, GetBehaviorFlagsString(BehaviorFlags), 
		GetPresentationParametersString(pPresentationParameters), pFullscreenDisplayMode));
	if(FAILED(hResult))
	{
		*ppReturnedDeviceInterface = 0;
		return hResult;
	}
	IDirect3DDevice9 *pReturnedDeviceInterface = *ppReturnedDeviceInterface;
	{
		DUMP_CMD_ALL(CreateDeviceEx,Adapter,DeviceType,hFocusWindow,BehaviorFlags,pPresentationParameters,pFullscreenDisplayMode,pReturnedDeviceInterface);
	}
	if(gInfo.RouterType == ROUTER_TYPE_HOOK)
	{
		pCStereoRenderer->AddRef();
		*ppReturnedDeviceInterface = (IDirect3DDevice9Ex*)pCStereoRenderer->m_Direct3DDevice.GetReal();
	}
	else
	{
		NSCALL(pStereoRenderer.QueryInterface(ppReturnedDeviceInterface));
	}
	pCStereoRenderer->SetDirect3DVersion(D3DVersion);
	return hResult;
}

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
#include <emmintrin.h>
#include <intrin.h>
#include <Shlobj.h>
#include "ProductNames.h"
#include "DX9AutoShift.h"
#include "BaseSwapChain.h"
#include "CommandDumper.h"

namespace
{
	// Staged strips whose event has not signalled by then are read back anyway, as the depth grid's are.
	const double kStripsTimeoutSeconds = 0.25;
}

ShiftFinder9::ShiftFinder9()
{
	m_Stage = StageIdle;
	m_StageFrame = 0;
	m_StageTime.QuadPart = 0;
	QueryPerformanceFrequency(&m_Freq);
	m_bStripsReady = false;
	SetRectEmpty(&m_dstRectLeft);
	SetRectEmpty(&m_dstRectRight);
}

void ShiftFinder9::Clear()
{
	ShiftFinder::Clear();

	m_pEvent = NULL;
	m_pMemoryBuffer = NULL;
	m_pPool = NULL;
	m_pDevice = NULL;
	m_Stage = StageIdle;
	m_bStripsReady = false;
}

HRESULT ShiftFinder9::Initialize(IDirect3DDevice9* pDevice, UINT dwCreateDeviceFlags, RECT* pLeftRect, RECT* pRightRect)
{
	if (m_bInitializationSuccessful)
		return S_OK;

	ShiftFinder::Initialize(pLeftRect, pRightRect);
	if(m_bInitializationSuccessful)
	{
		m_pDevice = pDevice;
		
		m_bDeviceIsMultithreaded = false;
		if(dwCreateDeviceFlags & D3DCREATE_MULTITHREADED)
			m_bDeviceIsMultithreaded = true;

		SetRect(&m_dstRectLeft,  0, 0, m_FrameSizeX, m_FrameSizeY);
		SetRect(&m_dstRectRight, 0, m_FrameSizeY, m_SearchAreaSizeX, 2 * m_FrameSizeY);

		HRESULT hResult;
		if(FAILED(hResult = pDevice->CreateRenderTarget(m_SearchAreaSizeX, 2 * m_FrameSizeY, D3DFMT_X8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &m_pPool, 0)))
		{
			m_bInitializationSuccessful = false;
			return hResult;
		}
		if(FAILED(hResult = pDevice->CreateOffscreenPlainSurface(m_SearchAreaSizeX, 2 * m_FrameSizeY, D3DFMT_X8R8G8B8, D3DPOOL_SYSTEMMEM, &m_pMemoryBuffer, 0)))
		{
			m_bInitializationSuccessful = false;
			return hResult;
		}
		//--- the render thread reads the strips back: only once this event says the copy is done ---
		if(!m_bDeviceIsMultithreaded && FAILED(pDevice->CreateQuery(D3DQUERYTYPE_EVENT, &m_pEvent)))
			m_pEvent = NULL;
		m_Stage = StageIdle;
		m_bStripsReady = false;
		return S_OK;
	}
	return E_FAIL;
}

bool ShiftFinder9::FindShift(CBaseSwapChain* pSwapChain)
{
	INSIDE;
	if(!m_bInitializationSuccessful || !IsIdle())
		return false;

	LPDIRECT3DSURFACE9 left = pSwapChain->m_pLeftBackBuffer;
	LPDIRECT3DSURFACE9 right = pSwapChain->m_pRightBackBuffer;
	UINT currentFrame = pSwapChain->m_nPresentCounter;
	if(FAILED(m_pDevice->StretchRect(left,  &m_srcRectLeft,  m_pPool, &m_dstRectLeft,  D3DTEXF_LINEAR)))
	{
		DEBUG_MESSAGE(_T("Autofocus StretchRect() for left view failed.\n"));
		return false;
	}
	if(FAILED(m_pDevice->StretchRect(right, &m_srcRectRight, m_pPool, &m_dstRectRight, D3DTEXF_LINEAR)))
	{
		DEBUG_MESSAGE(_T("Autofocus StretchRect() for right view failed.\n"));
		return false;
	}

	//----------------------------- just for debugging ------------------------------------
	//     D3DXSaveSurfaceToFile("SelectedLines.bmp", D3DXIFF_BMP, m_pPool, NULL, NULL);
	//-------------------------------------------------------------------------------------

	if(m_bDeviceIsMultithreaded)
	{
		//--- the search thread reads the strips back ---
		ShiftFinder::FindShift(currentFrame);
		return true;
	}
	if(m_pEvent)
		m_pEvent->Issue(D3DISSUE_END);
	m_Stage = StageCopied;
	m_StageFrame = currentFrame;
	QueryPerformanceCounter(&m_StageTime);
	return false;
}

bool ShiftFinder9::PollStagedSearch()
{
	INSIDE;
	if(m_Stage == StageIdle)
		return false;
	LARGE_INTEGER now;
	QueryPerformanceCounter(&now);
	const bool bLate = m_Freq.QuadPart == 0 ||
		double(now.QuadPart - m_StageTime.QuadPart) / double(m_Freq.QuadPart) >= kStripsTimeoutSeconds;

	if(m_Stage == StageCopied)
	{
		if(m_pEvent && !bLate)
		{
			const HRESULT hr = m_pEvent->GetData(NULL, 0, 0);
			if(hr == S_FALSE)
				return false;
			if(FAILED(hr))
			{
				m_Stage = StageIdle;		//--- device lost: the strips are gone ---
				return false;
			}
		}
		if(FAILED(m_pDevice->GetRenderTargetData(m_pPool, m_pMemoryBuffer)))
		{
			DEBUG_MESSAGE(_T("Autofocus GetRenderTargetData() failed.\n"));
			m_Stage = StageIdle;
			return false;
		}
		m_Stage = StageTransferred;
	}

	D3DLOCKED_RECT lockedRect;
	const HRESULT hr = m_pMemoryBuffer->LockRect(&lockedRect, NULL, D3DLOCK_READONLY | (bLate ? 0 : D3DLOCK_DONOTWAIT));
	if(hr == D3DERR_WASSTILLDRAWING)
		return false;
	m_Stage = StageIdle;
	if(FAILED(hr))
		return false;
	ConvertStrips(lockedRect);
	m_pMemoryBuffer->UnlockRect();

	//--- the base class takes the converted strips through GetRTData and wakes the search thread ---
	m_bStripsReady = true;
	ShiftFinder::FindShift(m_StageFrame);
	m_bStripsReady = false;
	return true;
}

void ShiftFinder9::ConvertStrips(const D3DLOCKED_RECT& lockedRect)
{
	BYTE* srcL = (BYTE*)lockedRect.pBits;
	BYTE* srcR = (BYTE*)lockedRect.pBits + m_FrameSizeY * lockedRect.Pitch;
	convert_X8R8G8B8_ToMonochrome(srcL, lockedRect.Pitch, m_ImageLeft,  m_FrameSizeX);
	convert_X8R8G8B8_ToMonochrome(srcR, lockedRect.Pitch, m_ImageRight, m_SearchAreaSizeX);
}

bool ShiftFinder9::GetRTData()
{
	INSIDE;
	//--- without D3DCREATE_MULTITHREADED the base class calls this on the render thread: PollStagedSearch has read ---
	//--- the strips back already ---
	if(!m_bDeviceIsMultithreaded)
		return m_bStripsReady;

	//--- the search thread, on a multithreaded device ---
	HRESULT hResult = S_OK;
	if(SUCCEEDED(m_pDevice->GetRenderTargetData(m_pPool, m_pMemoryBuffer)))
	{
		D3DLOCKED_RECT lockedRect;
		while ((hResult = m_pMemoryBuffer->LockRect(&lockedRect, NULL, D3DLOCK_READONLY | D3DLOCK_DONOTWAIT)) == D3DERR_WASSTILLDRAWING)
		{
			Sleep(0);
		}
		if(SUCCEEDED(hResult))
		{
			ConvertStrips(lockedRect);
			m_pMemoryBuffer->UnlockRect();
			return true;
		}
	}
	//--- the worker sets m_bThreadReady only after a search: this one ends here with no shift, or IsIdle() would ---
	//--- stay false and no search would start again until the next Reset ---
	m_bCurrentShiftValid = false;
	InterlockedExchange(&m_bThreadReady, TRUE);
	return false;
}


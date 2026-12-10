/*
* Project : iZ3D Stereo Driver
* Copyright (C) iZ3D Inc. 2002 - 2010
*/

#pragma once

#include <atlbase.h>
#include <d3d9.h>
#include <d3dx9tex.h>
#include "..\CommonUtils\System.h"
#include "..\S3DAPI\ImageProcessing.h"

class CBaseSwapChain;

//--- must be one object per swapchain ---
// The strips the search compares are copied out of the eye images on the GPU. On a device created with
// D3DCREATE_MULTITHREADED the search thread reads them back (GetRTData), as it always has. On any other device the
// render thread must, so it does so without waiting for the GPU: FindShift copies the strips and issues an event query,
// and PollStagedSearch, once per Present, reads them back only after that event has signalled (or kStripsTimeout has
// passed) and then starts the search. Without event queries the read-back happens at the next Present and waits for
// the GPU: CanSearchWithoutStall says so.
class ShiftFinder9 : public ShiftFinder
{
public:
	ShiftFinder9();
	~ShiftFinder9() { Clear(); }

	HRESULT Initialize(IDirect3DDevice9* pDevice, UINT dwCreateDeviceFlags, RECT* pLeftRect, RECT* pRightRect);
	void	Clear();

	// Starts a search on the eye images about to be presented: true when it started now (multithreaded device), false
	// when the strips are on their way (PollStagedSearch starts it) or nothing could be done.
	bool	FindShift(CBaseSwapChain* pSwapChain);
	// Once per Present: true when the staged strips arrived and their search started in this call.
	bool	PollStagedSearch();
	// Nothing staged and no search running: FindShift may be called.
	bool	IsIdle()					{ return m_Stage == StageIdle && IsCalculationComplete() != 0; }
	// A search costs the render thread no wait for the GPU: a multithreaded device, or event queries.
	bool	CanSearchWithoutStall()		{ return m_bDeviceIsMultithreaded || m_pEvent != NULL; }

protected:
	virtual bool GetRTData();
	void	ConvertStrips(const D3DLOCKED_RECT& lockedRect);

	CComPtr<IDirect3DDevice9>	m_pDevice;
	CComPtr<IDirect3DSurface9>	m_pPool;
	CComPtr<IDirect3DSurface9>	m_pMemoryBuffer;
	CComPtr<IDirect3DQuery9>	m_pEvent;		// behind the strips' copy; NULL on a multithreaded device or without queries

	//--- view selection rect's ---
	RECT m_dstRectLeft, m_dstRectRight;

	//--- the strips on their way to the CPU (device without D3DCREATE_MULTITHREADED) ---
	enum { StageIdle, StageCopied, StageTransferred };
	int				m_Stage;
	UINT			m_StageFrame;		// the Present the strips were copied in
	LARGE_INTEGER	m_StageTime;
	LARGE_INTEGER	m_Freq;
	bool			m_bStripsReady;		// converted by PollStagedSearch, for GetRTData on the render thread
};

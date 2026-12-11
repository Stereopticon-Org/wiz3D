/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The state of DX9 depth assist (auto-convergence, autofocus and the laser sight's aim depth): the scene-depth
// readback the renderer owns, and the loops each swap chain runs. The work is in BaseStereoRenderer_DepthAssist.cpp,
// the arithmetic that needs no device in DepthGrid9.h. See docs\stereo_controls_migration_plan.md, "Depth readback".

#pragma once

#include <atlbase.h>
#include <d3d9.h>

#include "DepthGrid9.h"
#include "..\Shared\AutoConvergence.h"

// Private data (DepthSourceTag_GUID) on a depth-stencil surface depth assist reads: one the wrapper created as a
// sampleable depth texture in place of the surface the game asked for (CBaseStereoRenderer::CreateDepthSourceSurface),
// or the level of a sampleable depth texture the game made itself (TagGameDepthTexture).
struct DepthSourceTag
{
	D3DFORMAT	originalFormat;		// what the game asked for, and what its GetDesc reports
	D3DFORMAT	textureFormat;		// INTZ, DF24, DF16 or RAWZ
	UINT		eyeWidth;
	UINT		eyeHeight;
	UINT		textureHeight;		// eyeHeight, or twice it in the wide target, whose left eye is the top half
	BOOL		wide;
	// The game's own depth texture (an INTZ one a 3D Vision era game samples): a texture level to the game as well, so
	// the stand-in's disguise (GetContainer, depth copies) does not apply to it.
	BOOL		gameTexture;
};

extern const GUID DepthSourceTag_GUID;

// The stand-ins alive. Each carries a token (private data, D3DSPD_IUNKNOWN) that D3D releases when it destroys the
// surface, so a stand-in the game keeps across a D3D9Ex ResetEx stays counted and one it releases stops being counted,
// whenever either happens. The count is shared with the tokens, so it outlives a renderer whose surfaces were leaked.
class DepthSourceLiveCount
{
public:
	DepthSourceLiveCount();
	~DepthSourceLiveCount();
	LONG	Get() const;
	HRESULT	Track(IDirect3DSurface9* pSurf);	// counts pSurf until D3D destroys it

	struct Shared;
private:
	Shared*	m_pShared;
	DepthSourceLiveCount(const DepthSourceLiveCount&);
	DepthSourceLiveCount& operator=(const DepthSourceLiveCount&);
};

// Why the depth buffer is not what depth assist is reading (debug page and log). The first group is decided when a
// depth surface is created, the second each frame.
enum DepthSourceStatus
{
	dssReading = 0,
	dssSwitchedOff,			// the profile's DepthAssistDepthBuffer is 0
	dssMultisampled,		// a multisampled depth surface cannot be made sampleable on every vendor
	dssMonoDepthTextures,	// the profile keeps depth textures mono, so there would be no right-eye twin
	dssFormat,				// no sampleable stand-in for the format (probe failed, stencil with DF24 only, lockable or float)
	dssNotStereo,			// the stand-in did not come out as a stereo pair, so the game got its own surface back
	dssNoSurface,			// no depth surface of the presented size has been created since depth assist was wanted
	dssNoScenePass,			// none of those took a pass of enough draws in the sampled frames
	dssNoProjection,		// the pass's draws had no driver projection with a depth map (mono, orthographic, RHW)
	dssResources,			// a render target, the read-back surface or a shader could not be created
	dssCount
};

const char* DepthSourceStatusName(int status);

// One pass's draws on a candidate surface, between depth clears (or a switch to another candidate).
struct DepthPassStats
{
	DWORD	draws;				// every draw with the surface bound
	DWORD	gameDraws;			// stereo depth-writing draws through the game's projection
	DWORD	syntheticDraws;		// stereo depth-writing draws under the synthetic driver projection
	int		lastKind;			// wiz3d::stereo::dx9::DepthMapKind of the latest of those
	float	gameM22, gameM23;	// the game projection's z row (GameDepthRow) at the latest game draw
	float	syntheticQ;			// the synthetic projection's _33 at the latest synthetic draw
	enum { kRanges = 4 };
	float	minZ[kRanges], maxZ[kRanges];	// the viewport depth ranges those draws used, with how many each
	DWORD	rangeDraws[kRanges];
	int		ranges;
	float	clearZ;				// the depth the surface was cleared to before the pass
	bool	haveClearZ;

	void Reset()
	{
		draws = gameDraws = syntheticDraws = 0;
		lastKind = 0;
		gameM22 = gameM23 = 0.f;
		syntheticQ = 0.f;
		ranges = 0;
		clearZ = 1.f;
		haveClearZ = false;
	}
};

// What a read-back grid needs from the frame it was drawn in.
struct DepthSnapshot9
{
	wiz3d::stereo::DepthMap	map;	// stored depth to invW, viewport included (what the first pass applied)
	float	minZ, maxZ;				// the viewport depth range the map includes
	float	skyInvW;
	int		kind;					// DepthMapKind: the convergence unit of the samples
	float	separation;				// the frame's canonical s
	float	convergence;			// the C the left eye was drawn with
	float	eyeSepLeft;				// the left eye's e (the sampled eye)
	DWORD	draws;
};

// The scene-depth readback: candidate surfaces, the pass being counted, the GPU reduction's resources and the slots
// a grid travels through from the reduction to the CPU. One per renderer; it serves the primary swap chain.
class DepthReadback9
{
public:
	enum { kSlots = 2 };

	struct Slot
	{
		CComPtr<IDirect3DTexture9>	pGrid;		// the last level of the reduction, kDepthGridWidth x kDepthGridHeight R32F
		CComPtr<IDirect3DSurface9>	pGridSurf;
		CComPtr<IDirect3DSurface9>	pSysMem;	// GetRenderTargetData's destination
		CComPtr<IDirect3DQuery9>	pEvent;		// signalled once the reduction has run; NULL where events are unsupported
		bool						pending;	// reduced and issued, not read back yet
		LARGE_INTEGER				issued;
		DepthSnapshot9				snapshot;
	};

	// The projections draws go through, as UpdateProjectionMatrix last chose them: for vertex shaders the driver
	// projection (synthetic, or the game's own when it has one), for fixed function the game's.
	struct Projection
	{
		bool	synthetic;
		float	syntheticQ;
		bool	haveRow;
		float	m22, m23;
	};

	DepthReadback9();
	void	ReleaseResources();	// the reduction's targets, read-back surfaces, queries and shaders
	void	ReleaseDevice();	// those, and everything else tied to the device: before a Reset or when the engine stops

	// Resources.
	Slot							slots[kSlots];
	CComPtr<IDirect3DTexture9>		pLevels[wiz3d::stereo::dx9::kDepthGridMaxLevels];	// all levels but the last
	wiz3d::stereo::dx9::DepthGridLevel levels[wiz3d::stereo::dx9::kDepthGridMaxLevels];
	int								levelCount;
	UINT							levelsForWidth, levelsForHeight;
	CComPtr<IDirect3DPixelShader9>	pFirst, pFirstRAWZ, pMax;
	bool							failed;			// creation failed: no more attempts until the next Reset

	// The StretchRect emulation for stand-ins (CBaseStereoRenderer::StretchRectDepthSource), made on first use.
	CComPtr<IDirect3DPixelShader9>	pCopy, pCopyRAWZ;
	CComPtr<IDirect3DSurface9>		pCopyTarget;	// the colour target bound with the destination: its size, NULL format
	UINT							copyTargetWidth, copyTargetHeight;	// where the driver has it

	// Candidates and the pass. Draws are looked at only in an armed frame: outside one, binding a depth surface costs
	// a flag test, and arming looks at the surface bound then.
	DepthSourceLiveCount			liveSurfaces;	// stand-ins alive (kept across Reset: D3D9Ex resources survive it)
	int								createStatus;	// DepthSourceStatus of the latest presented-size surface not made sampleable
	bool							boundIsCandidate;
	DepthSourceTag					boundTag;
	CComPtr<IDirect3DSurface9>		pPassSurf;		// the candidate the open pass draws to (held for at most a frame)
	DepthSourceTag					passTag;
	DepthPassStats					pass;
	IDirect3DSurface9*				pClearedSurf;	// identity only: the candidate last cleared, and its clear depth
	float							clearedZ;
	Projection						vs, fixed;

	// The frame.
	bool							armed;			// this frame may take a snapshot
	int								writeSlot;
	bool							wroteThisFrame;
	DWORD							bestDraws;		// the draws of the pass reduced this frame
	int								frameReason;	// why this armed frame has no snapshot so far
	int								frameStatus;	// DepthSourceStatus of the latest armed frame
	LARGE_INTEGER					lastArm;
	LARGE_INTEGER					lastSample;		// the latest grid read back
	bool							wanted;			// depth assist or the laser sight was on at the latest Present
	LARGE_INTEGER					wantedSince;	// when they last came on: the depth buffer's time to deliver

	// The latest grid read back, for the primary swap chain's loops.
	float							cells[wiz3d::stereo::kDepthGridMaxCells];
	DepthSnapshot9					harvested;
};

// One swap chain's loops and its use of the colour correlator (ShiftFinder9).
struct DepthAssistSC9
{
	wiz3d::stereo::AutoConvergenceState	autoConvergence;
	wiz3d::stereo::AutofocusState		autofocus;
	wiz3d::stereo::AimDepthState		aim;
	float	lastManual;					// the manual convergence last frame, for autofocus's re-record
	bool	haveLastManual;
	int		sampleKind;					// DepthMapKind of the latest depth sample: a change of unit resets the loops
	float	minConvergence;				// both loops' floor, from the latest sample fed to them and held until the next:
										// ConvergenceFloorFromNearPlane of a depth sample's map, 0 after a correlator one

	bool	kickCorrelator;				// UpdateDepthAssist's decision for this Present's DrawOSD
	bool	correlatorPending;			// a search started (in DrawOSD, after this Present's UpdateDepthAssist), its
										// result not taken yet
	float	correlatorSeparation;		// the frame the kicked images were drawn with, and the width the game frame has
	float	correlatorConvergence;		// in the images it compares
	float	correlatorFrameWidth;
	LARGE_INTEGER lastCorrelatorKick;

	// Telemetry for the debug page and the log.
	int		source;						// 0 none, 1 depth buffer, 2 correlator: where the latest sample came from
	LARGE_INTEGER lastSampleTime;
	float	nearestInvW, aimInvW;		// the latest samples
	int		mapKind;
	float	target, applied;
	int		samplesThisSecond;
	LARGE_INTEGER secondStart;
	float	sampleRate;
	int		loggedSource, loggedStatus;
	bool	loggedCorrelatorOff;
	LARGE_INTEGER lastStatusLog;		// the last status line in wiz3D_proxy.log (CollectDebugInformation)

	DepthAssistSC9();
	void	ResetLoops();
	void	OnDeviceReset();			// the correlator is re-created with the swap chain
};

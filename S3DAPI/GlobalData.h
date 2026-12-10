/* 
* Project : iZ3D Stereo Driver
* Copyright (C) iZ3D Inc. 2002 - 2010
*/

#pragma once

#include "S3DAPI.h"
#include "Logging.h"
#include "DXGIType.h"
#include <tchar.h>
#include "iZ3DShutterServiceAPI.h"

//--- camera default values ---
#define DEFAULT_FOV			(D3DX_PI / (3.0f + 1.0f / 3.0f)) // 54 degrees
#define DEFAULT_ZNEAR		1.f
#define DEFAULT_ZFAR		1e+7f
#define STEP_MULTIPLIER		0.001f

//--- stereo controls: the clip-space pair of Shared\StereoControls.h ---
// Separation: disparity of a point at infinity, as a fraction of the screen width. One magnitude per game; a frame
// renders it with the sign of the active preset's convergence (DataInput::Separation).
#define DEFAULT_SEPARATION				0.05f
#define MAX_SEPARATION					0.25f		//--- magnitude ---
#define KEY_STEP_SEPARATION				0.0025f
// Convergence: distance of the zero-parallax plane, in the backend's unit, one per preset. The hotkeys multiply or
// divide it by KEY_FACTOR_CONVERGENCE, which works across games whose convergence runs from 0.5 to several hundred.
#define DEFAULT_CONVERGENCE				10.0f
#define MIN_CONVERGENCE					1e-3f		//--- magnitude ---
#define MAX_CONVERGENCE					1e+6f		//--- magnitude ---
#define KEY_FACTOR_CONVERGENCE			1.02f
// Auto-convergence budget: the largest pop-out the auto-convergence loop allows the nearest object, per eye, as a
// fraction of the eye image width. One value per game.
#define DEFAULT_AUTOCONVERGENCE_BUDGET	0.025f
#define MIN_AUTOCONVERGENCE_BUDGET		0.005f
#define MAX_AUTOCONVERGENCE_BUDGET		0.10f
#define KEY_STEP_AUTOCONVERGENCE_BUDGET	0.0025f

enum RouterType
{
	ROUTER_TYPE_INTERFACE      = 0,
	ROUTER_TYPE_HOOK           = 1,
	ROUTER_TYPE_DISABLE_DRIVER = 2
};

enum DeviceModes
{
	DEVICE_MODE_FORCEFULLSCREEN,			//--- force fullscreen ---
	DEVICE_MODE_FORCEWINDOWED,				//--- force windowed ---
	DEVICE_MODE_RESERVED,
	DEVICE_MODE_AUTO,						//--- auto select on creation ---
};

enum MultiWindowsModes
{
	MULTI_WINDOWS_MODE_AUTO,						//--- auto select on creation ---
	MULTI_WINDOWS_MODE_MULTIHEAD,					//--- dual-head mode ---
	MULTI_WINDOWS_MODE_SWAPCHAINS,					//--- multi swap-chains windowed mode ---
	MULTI_WINDOWS_MODE_APPLICATION,					//--- single window mode as application set ---
	MULTI_WINDOWS_MODE_SIDEBYSIDEWINDOWED			//--- like DEVICE_MODE_SWAPCHAINS but on one monitor ---
};

enum PresenterMode
{
	SHUTTER_MODE_MULTITHREADED,
	SHUTTER_MODE_MULTIDEVICE,
	SHUTTER_MODE_ATIQB,
	SHUTTER_MODE_UMHOOK_D3D9,
	SHUTTER_MODE_UMHOOK_D3D10 = SHUTTER_MODE_UMHOOK_D3D9,
	SHUTTER_MODE_SIMPLE,
	SHUTTER_MODE_UMHOOK_D3D9EX,
	SHUTTER_MODE_IZ3DKMSERVICE,						//--- kernel mode iZ3D shutter service
	SHUTTER_MODE_MAX_VALUE = SHUTTER_MODE_IZ3DKMSERVICE,
	SHUTTER_MODE_AUTO = -1,
	SHUTTER_MODE_DISABLED = -2
};

enum SecondWindowMessage
{
	SWM_MOVE_SECOND_WINDOW,
	SWM_SHOW_SECOND_WINDOW,
	SWM_HIDE_SECOND_WINDOW,
	SWM_MOVE_APP_WINDOW,
	SWM_RESTORE_APP_WINDOW,
};

enum TDisplayScalingMode
{
	DISPLAY_SCALING_NONE,					// 0 == No Scaling (or Scaling Unknown)
	DISPLAY_SCALING_TOP_LEFT,				// 1 == Image started from top left corner. (black padding right bottom)
	DISPLAY_SCALING_SCALED,					// 2 == Scaling (N.B. Aspect Ratio may change)
	DISPLAY_SCALING_CENTERED,				// 3 == Centering (black padding around)
	DISPLAY_SCALING_SCALEDASPECT,			// 4 == Scaling (Fixed Aspect Ratio Touch-from-inside, black bars may appear)
	DISPLAY_SCALING_SCALEDASPECTEX			// 5 == Scaling (Fixed Aspect Ratio Touch-from-outside, some data loss is possible)
};

// What drives the convergence a preset renders with, on top of its own (manual) value.
enum DepthAssistMode
{
	DEPTH_ASSIST_OFF				= 0,	//--- the preset's convergence as it is ---
	DEPTH_ASSIST_AUTOCONVERGENCE	= 1,	//--- pulled in when the nearest object pops out further than the budget ---
	DEPTH_ASSIST_AUTOFOCUS			= 2,	//--- follows what is at the centre of the screen ---
};

// A convergence preset. The game's three (Num 7 / 8 / 9) are its base convergence, half of it and double it, unless a
// profile sets them (ReadCurrentProfile derives the ones no profile layer names).
struct CameraPreset
{
	float Convergence;						//--- zero-parallax distance; negative for a game whose depth runs the other way ---
	int   DepthAssist;						//--- DepthAssistMode ---
};

#define DEBUG_INFO_PAGES_COUNT 4

struct DataInput
{
	bool  StereoActive;
	bool  SwapEyes;
	bool  ShowWizardAtStartup;
	bool  ShowFPS;
	bool  ShowHotKeyOSD;
	bool  LaserSightEnable;
	CameraPreset Preset[3];
	DWORD ActivePreset;
	DWORD DebugInfoPage;
#ifndef FINAL_RELEASE
	float ZNear;
	float Multiplier;
#endif
	// One per game, not per preset, and a magnitude: 0..MAX_SEPARATION, Num +/- step it. A frame renders with
	// +Separation while the active preset's convergence is >= 0 and -Separation while it is negative (a game whose depth
	// runs the other way needs both negative). wiz3d::stereo::Snapshot applies that sign; it is the only place that does.
	float Separation;
	// One per game, not per preset: see DEFAULT_AUTOCONVERGENCE_BUDGET. Alt+Num +/- steps it.
	float AutoConvergenceBudget;
	// The separation, the presets and the budget as the profile was last loaded (constructor defaults, then the XML
	// layers). Ctrl+F5 restores them through ResetToLoadedValues(), so a user who has been tuning with the hotkeys can get
	// back to the starting point without restarting the game.
	float SeparationAtLoad;
	CameraPreset PresetAtLoad[3];
	float AutoConvergenceBudgetAtLoad;
	CameraPreset* GetActivePreset() { return &Preset[ActivePreset]; }
	void SwitchCurrentPresetAutofocus();
	bool IsChanged(DataInput& inputOther);
	bool IsStereoParamChanged(DataInput& inputOther);
	// Call after a profile load so Ctrl+F5 has the loaded state to restore to.
	void SnapshotLoadedValues()
	{
		SeparationAtLoad = Separation;
		for (int i = 0; i < 3; ++i) PresetAtLoad[i] = Preset[i];
		AutoConvergenceBudgetAtLoad = AutoConvergenceBudget;
	}
	// Called from the Ctrl+F5 handler (KeyboardHook.cpp, RELOAD_BASE_PROFILE).
	void ResetToLoadedValues()
	{
		Separation = SeparationAtLoad;
		for (int i = 0; i < 3; ++i) Preset[i] = PresetAtLoad[i];
		AutoConvergenceBudget = AutoConvergenceBudgetAtLoad;
	}
	DataInput ()
	{
		ActivePreset = 0;  // start on the base convergence
		Separation = DEFAULT_SEPARATION;
		// Base / half / double convergence (Num 7 / 8 / 9), with auto-convergence on. A profile load derives presets 1 and
		// 2 again from the game's preset 0 (ApplyPresetLayers in ReadData.cpp).
		Preset[0].Convergence		= DEFAULT_CONVERGENCE;
		Preset[1].Convergence		= DEFAULT_CONVERGENCE * 0.5f;
		Preset[2].Convergence		= DEFAULT_CONVERGENCE * 2.f;
		for (int i = 0; i < 3; ++i)
			Preset[i].DepthAssist	= DEPTH_ASSIST_AUTOCONVERGENCE;
		AutoConvergenceBudget	= DEFAULT_AUTOCONVERGENCE_BUDGET;
		StereoActive		= true;	// A2: default-enable stereo so the DX10/11 wrapper actually does L/R work without requiring the numpad-* hotkey toggle. iZ3D originally relied on the user/Control Center to flip this; for testing we want stereo on out of the gate.
		SwapEyes			= false;
		ShowWizardAtStartup = false;
		DebugInfoPage		= 0;
		LaserSightEnable	= false;
		ShowFPS 			= false;
		ShowHotKeyOSD 		= false;
#ifndef FINAL_RELEASE
		ZNear				= 1.0f;
		Multiplier			= 1.0f;
#endif
		// The Ctrl+F5 restore target until a profile loads; ReadCurrentProfile snapshots again once it has read every
		// layer.
		SnapshotLoadedValues();
	}
};

// Num /: cycles the active preset's depth assist, auto-convergence -> autofocus -> off -> auto-convergence.
inline void DataInput::SwitchCurrentPresetAutofocus()
{
	CameraPreset* p = GetActivePreset();
	switch (p->DepthAssist)
	{
	case DEPTH_ASSIST_AUTOCONVERGENCE:	p->DepthAssist = DEPTH_ASSIST_AUTOFOCUS;		break;
	case DEPTH_ASSIST_AUTOFOCUS:		p->DepthAssist = DEPTH_ASSIST_OFF;				break;
	default:							p->DepthAssist = DEPTH_ASSIST_AUTOCONVERGENCE;	break;
	}
}

// Whether the state UserProfile.xml keeps has changed: the deferred WriteInputData fires on it.
inline bool DataInput::IsChanged(DataInput& inputOther)
{
	// Every preset, not only the active one: Ctrl+F5 restores all three.
	for (int i = 0; i < 3; ++i)
		if (Preset[i].Convergence != inputOther.Preset[i].Convergence ||
			Preset[i].DepthAssist != inputOther.Preset[i].DepthAssist)
			return true;
	return StereoActive						!= inputOther.StereoActive	||
		ActivePreset						!= inputOther.ActivePreset	||
		SwapEyes							!= inputOther.SwapEyes		||
		Separation							!= inputOther.Separation	||
		AutoConvergenceBudget				!= inputOther.AutoConvergenceBudget;
}

inline bool DataInput::IsStereoParamChanged(DataInput& inputOther)
{
	return Separation						!= inputOther.Separation	||
		GetActivePreset()->Convergence		!= inputOther.GetActivePreset()->Convergence ||
		GetActivePreset()->DepthAssist		!= inputOther.GetActivePreset()->DepthAssist ||
		SwapEyes							!= inputOther.SwapEyes;
}

enum EventId
{
	SCREENSHOT,
	TOGGLE_STEREO,         
	INCREASE_ZPS,
	DECREASE_ZPS,
	INCREASE_STEREOBASE,
	DECREASE_STEREOBASE,
	SWAP_EYES,
	SET_PRESET_1,
	SET_PRESET_2,
	SET_PRESET_3,
	TOGGLE_AUTOFOCUS,
	TOGGLE_LASER_SIGHT,
	TOGGLE_WIZARD,
	TOGGLE_FPS,
	TOGGLE_HOTKEY,
	TOGGLE_SHOW_OSD,
	// 0.4.1 ShaderHunter — hotkey is itself the entry (no config gate).
	// IDs always compiled in; the KeyboardHook switch dispatches to
	// wrapper-registered function pointers (null-safe no-op if no wrapper
	// registered a handler).
	TOGGLE_SHADER_HUNT,
	HUNT_PREV_SHADER,
	HUNT_NEXT_SHADER,
	HUNT_CAPTURE_SHADER,
	// 0.5.0 ShaderHunter: Numpad 4 force-mono the currently cycled CRC. Writes
	// a <Mono> entry to the per-user UserProfile.xml so the fix persists, and
	// hot-applies via g_ProfileData so the user sees the effect immediately.
	// The toast asks them to upstream the fix to github.com/Stereopticon-Org/wiz3D.
	HUNT_MONO_CURRENT_SHADER,
	// 0.5.0 ShaderHunter: Numpad 5 toggle hunt granularity between CRC-level
	// (default) and Draw-level. In Draw mode, Numpad 1/2 cycles through the
	// individual draw calls of the currently-selected CRC within a frame —
	// essential for shaders used many times per frame (Unity UI) where only
	// one specific draw is the element you want.
	HUNT_TOGGLE_GRANULARITY,
	// 0.4.1 runtime reload: re-reads BaseProfile.xml / UserProfile.xml
	// between frames so authors can iterate on ShaderPatch entries without
	// restarting the game. Feature-tag changes don't fully propagate (the
	// Feature registry is a static set up at CreateDevice time); CRC-keyed
	// data in g_ProfileData DOES. See docs/SHADER_FIXES.md.
	RELOAD_BASE_PROFILE,
	INCREASE_PRESENTER_SLEEP_TIME,
	DECREASE_PRESENTER_SLEEP_TIME,
	INCREASE_PRESENTER_FLUSH_TIME,
	DECREASE_PRESENTER_FLUSH_TIME,
	// Alt+Num +/-: the auto-convergence budget. The names are the legacy ConvergenceShift ones, kept so that user key
	// remaps (<ConvergenceShiftIncrease Key=.../>) keep working.
	INCREASE_CONVERGENCE_SHIFT,
	DECREASE_CONVERGENCE_SHIFT,
	// Ctrl+Alt+Num +/-: retired, they do nothing. Kept so the table and user key remaps stay valid.
	INCREASE_CONVERGENCE_SHIFT_FINE,
	DECREASE_CONVERGENCE_SHIFT_FINE,
#ifndef FINAL_RELEASE
	// DEBUG events!!!
	INCREASE_ZNEAR,
	DECREASE_ZNEAR,
	INCREASE_MULTIPLIER,
	DECREASE_MULTIPLIER,
	SWITCH_DEBUG_INFO_PAGE,
#endif
	MAX_EVENTS
};

struct HotKeyInfo
{
	char*   HotKeyName;
	EventId id;
	DWORD   code;
};

struct WizHotKey{
	WPARAM wParam;
	bool isPressed;
};

struct WizardKeyInfo
{
	bool shiftMultKey;
	WizHotKey keys[8];
};

typedef void (* MakeScreenshotCallback)();

class GlobalInfo
{
public:
	// app global data
	TCHAR		ProfileName[MAX_PATH];
	TCHAR		Params[MAX_PATH];
	TCHAR		DriverDirectory[MAX_PATH];
	TCHAR       ApplicationName[MAX_PATH];
	TCHAR       ApplicationFileName[MAX_PATH];
	LPTSTR      CmdLine;
	TCHAR       Vendor[20];
	HMODULE		hOutputDLL;
	DWORD		OutputCaps;
	bool	 	SpanModeOn;
	bool		WizardWasShown;
	UINT64		EID;
	// Diagnostic: per-source flags for which profile XML(s) matched our
	// exe to a real <Profile><File Name="..."/></Profile> entry. All three
	// stay false when ProfileName gets set via the exe-name fallback in
	// ReadProfilesRouterType. Used by per-wrapper startup diagnostics so
	// logs can distinguish:
	//   * Real BaseProfile.xml match (the iZ3D-shipped game list)
	//   * Community profile match (user-contributed CommunityProfile.xml,
	//     only attempted if Base didn't match)
	//   * User profile match (UserProfile.xml in current-user appdata,
	//     always attempted and can override Base/Community)
	// "Matched" overall = bMatchedInBase || bMatchedInCommunity || bMatchedInUser.
	bool		bMatchedInBase;
	bool		bMatchedInCommunity;
	bool		bMatchedInUser;

	// API
	DWORD		RenderTargetCreationMode;	// 0 - mono, 1 - stereo, 2 - auto
	DWORD		BltSrcEye;	// 0 - left, 1 - right
	DWORD		BltDstEye;	// 0 - left, 1 - right
	DWORD		DrawType;	// 0 - mono, 1 - stereo, 2 - auto
	bool		LastDrawStereo;

	// config data
	// 0.4.1: these fields used to live under #ifdef ZLOG_ALLOW_TRACING /
	// #ifndef FINAL_RELEASE, but modern consumers (ShaderHunter9/10,
	// S3DWrapperD3D10, DX9ShaderConverter, ShaderWrapper, etc.) reference
	// them ungated so stripping them under FINAL_RELEASE breaks the link.
	// Keeping them always-present (~16 bytes) decouples the field layout
	// from FINAL_RELEASE and lets the preprocessor flag strip only the
	// DEBUG_TRACE call-sites it was meant to. pTrace stays gated because
	// its type (zlog::SEVERITY*) comes from ZLOg.h, whose zlog namespace
	// is itself #ifdef ZLOG_ALLOW_TRACING; nothing outside the gate uses it.
	TCHAR       LogFileName[MAX_PATH];
	TCHAR		LogFileDirectory[MAX_PATH];
#ifdef ZLOG_ALLOW_TRACING
	zlog::SEVERITY*	pTrace;
#endif
	bool		ShowDebugInfo;
	bool		DumpOn;
	bool		DumpInitialData;
	bool		DumpVS;
	bool		DumpPS;
	bool		DumpMeshes;
	bool		DumpStereoImages;
	bool		UseR32FDepthTextures;
	bool		LockableDepthStencil;
	bool		ClearBeforeEveryDrawWhenDoDump;
	bool		ReplaceDSSurfacesByTextures;
	bool		TwoPassRendering;

	TCHAR       OutputMethodDll[40];
	DWORD       OutputMode;
	DWORD		OutputSpanMode;
	DWORD		DisplayScalingMode;
	DWORD		DisplayNativeWidth;
	DWORD		DisplayNativeHeight;
	DXGI_RATIONAL	DisplayNativeFrequency;
	INT			ShutterMode;
	INT			ShutterRefreshRate;
	bool		ExtractDepthBuffer;
	bool		DrawMonoImageOnSecondMonitor;
	bool		UseMonoDeviceWrapper;
	// Option B (Stage 2): when true, S3DWrapperD3D10.dll's DDI hooks
	// (OpenAdapter10/_2 -> Hook_CreateDevice -> HookDeviceFuncs) are
	// SKIPPED, leaving the game's call chain to flow through the
	// d3d11.dll-proxy COM-vtable wrappers only. Side-steps the Win11
	// D3D11.10 DDI incompatibility that broke the legacy iZ3D hook path.
	// Default true for the Option B migration; flip to false to roll
	// back to the legacy DDI hook path.
	bool		UseCOMWrap;
	// Option B (Stage 4b.3 gate): controls whether the d3d11.dll proxy's
	// D3D11CreateDeviceAndSwapChain path wraps the returned IDXGISwapChain
	// in our SwapChain11Proxy. Required for stereo output — without it
	// the Present hook never fires, so there's no SBS composite. Default
	// true now that Stage 4d (SBS composite) has shipped; flip to false
	// only to diagnose swap-chain wrap regressions in specific games
	// (BioShock historically; #119 ResizeBuffers E_ACCESSDENIED).
	bool		UseCOMWrapSwapChain;
	// Option B (Stage 4b.8 gate): drives the per-eye Replay sweep in
	// SwapChain11Proxy::Present(Pre). Required for stereo output —
	// without it the right-eye sibling textures never get populated,
	// so the SBS composite shows the same image on both halves. Default
	// true now that Stage 4c (per-eye CB math) and 4e (shader analyzer)
	// have shipped; flip to false only as a dev escape hatch.
	bool		UseCOMWrapReplay;
	// DX10/11 diagnostic: capture per-frame trace for this many frames then
	// auto-disable. 0 = off. When > 0, each Present writes a detailed event
	// stream (OMSet/Clear/Draw/replay-boundary marks with per-eye context)
	// into wiz3D_proxy.log so we can compare what the right-eye replay pass
	// actually does against the left-eye live pass.
	DWORD		VerboseFrameTrace;
	// DX10/11 diagnostic: skip this many Presents before starting the
	// VerboseFrameTrace capture. 0 (default) starts on the first Present.
	// Useful when the first frames are just a loading splash and the
	// interesting state is further in (e.g. set to 600 to start ~10s into
	// gameplay at 60fps).
	DWORD		FrameTraceStartFrame;
	// DX10/11 COM-wrap, per game: find inverse view-projections numerically in constant buffers no shader analysis
	// reaches (deferred lighting's pixel-shader-only buffers) and patch them for the right eye.
	bool		DetectInverseMatrix;
	// 0.4.3 (issue #48): per-game override to disable the Task #77 sub-native
	// auto-upscale path. Some engines (Hothead's Deathspank trilogy) break
	// when wiz3D widens their 1024x768 back-buffer to panel-native and then
	// pre-scale-RT-redirects their draws -- end result is a black screen
	// with audio still playing. Setting <DisableAutoUpscale Value="1"/> in
	// the per-game BaseProfile.xml block keeps the game at its original
	// back-buffer size so it renders, at the cost of letterbox on a panel
	// larger than the game's requested resolution.
	bool		DisableAutoUpscale;
	// DX10/11 COM-wrap, per game: patch the right eye's constants at draw time, for the shader about to read them.
	bool		PatchConstantsAtDraw;
	// DX10/11 COM-wrap: issue each draw twice live instead of recording the frame and replaying it at Present.
	bool		DuplicateDraws;
	// Option B (Stage 4c): internal dev override for the right eye's clip
	// separation e in the DX10/11 COM-wrap path. Not surfaced in the
	// user-facing wiz3D_Config.xml — the user adjusts stereo via the
	// standard Separation/Convergence controls (the game's Separation and
	// the active preset's Convergence, hotkey-bound to Num +/-). This stays in
	// GlobalInfo so a developer can set it non-zero in code (or restore the
	// XML entry) for diagnostic A/B comparison. Zero (default) means "use
	// the frame's e" (wiz3d::stereo::Snapshot).
	float		COMWrapEyeShift;
	bool		CollectDebugInformation;
	// 0.4.1 ShaderHunter: wrapper-side hotkey handlers. S3DAPI's
	// KeyboardHook dispatches to these if non-null; otherwise the hotkey
	// is a silent no-op (the wrapper that would handle it isn't loaded).
	// S3DWrapperD3D10 sets these from InitDirectories; other wrappers
	// may set equivalents when their own ShaderHunter port lands.
	// The system is always wired — Numpad 0 enters hunt mode on demand,
	// no config knob gating; zero cost when IsActive() is false.
	void      (*HuntToggleHandler)();
	void      (*HuntPrevHandler)();
	void      (*HuntNextHandler)();
	void      (*HuntCaptureHandler)();
	// 0.5.0: Numpad 4 "mono this CRC" — hot-apply mono via g_ProfileData and
	// persist to the per-user UserProfile.xml so the fix survives a restart.
	void      (*HuntMonoCurrentHandler)();
	// 0.5.0: Numpad 5 toggle hunt granularity CRC <-> Draw. See EventId notes.
	void      (*HuntToggleGranularityHandler)();
	// 0.4.1 runtime profile reload: Ctrl+F5 triggers this. The wrapper's
	// handler sets a between-frames flag; the actual re-parse happens in
	// SwapChain11Proxy::OnPresentBoundaryPost once no draws are inflight.
	void      (*ProfileReloadHandler)();
	DWORD       ScreenshotType;
	bool		FixVistaSP1ResetBug;
	bool		DisableGammaApplying;
	TCHAR       Language[40];

	// profile data
	DWORD		RouterType;
	bool		DisableD3D10Driver;
	bool		EnableStereo;
	bool		AlternativeSetFullscreenStateOrder;

	// 0.5.1 Vulkan implicit-layer auto-registration. When 1, the Vulkan
	// wrapper writes one HKCU value naming its layer JSON on first run of
	// a profile-matched game, so native-port Vulkan hosts (Longshot,
	// RPCS3, KytyPS5, Triforce) load the layer automatically without a
	// vulkan-1.dll proxy or launch script. HKCU scope, no admin. See
	// S3DAPI/VulkanImplicitLayer.h for mechanism. Default 0 until the
	// passthrough-for-unknown-exe safety net ships.
	bool		EnableAutoImplicitLayer;

	bool		ShowFPS;
	// Tri-state in 0.4.0 (was a bool). 0 = fully off (no strip, no popup),
	// 1 = popup-only (strip appears for 2s on setting change, else hidden)
	// -- the default, 2 = always-on strip. The OSD toggle hotkey (Shift+F1,
	// inherited from iZ3D's HUD-toggle binding) cycles 2 <-> 0 while leaving
	// popup = 1 untouched for the common case where the user just doesn't
	// want a persistent HUD. WantStatus() reads it directly.
	DWORD		ShowOSD;
	DWORD		SeparationMode;
	DWORD		FrustumAdjustMode;
	FLOAT		BlackAreaWidth;
	INT			PresenterSleepTime;
	FLOAT		PresenterFlushTime;
	FLOAT		PresenterMaxLagPercent;
	DWORD		DeviceMode;
	DWORD		MultiWindowsMode;
	DWORD		ModeObtainingDepthBuffer;
	bool		DisableFullscreenModeEmulation;
	bool		ForceVSyncOff;
	bool		EnableAA;
	bool		WideRenderTarget;
	bool		CommandBuffering;
	bool		RenderTargetBuffering;

	// Resource creation
	bool        MonoRenderTargetTextures;
	bool        MonoRenderTargetSurfaces;
	bool        MonoDepthStencilTextures;
	bool        MonoDepthStencilSurfaces;

	// VS Creation
	bool		AlwaysModifyShaders;
	// Global user-opt-in equivalent of AlwaysModifyShaders. Set via
	// wiz3D_Config.xml -> DefaultProfile/TryModifyAllShaders=1 when the user
	// is troubleshooting a "flat shader" symptom (crosshairs / HUD / UI
	// element rendering at screen depth) in a game that doesn't yet have a
	// per-game profile entry. OR'd into the gate alongside the per-profile
	// AlwaysModifyShaders flag and per-shader <Modify=1> entries, so a user
	// can experiment without editing BaseProfile.xml. Defaults off because
	// blanket modification can introduce artefacts in post-process-heavy
	// games (full-screen quads separating, depth-reconstruction drift,
	// shadow-map distortion). See the Config.xml comment block for the
	// trade-off summary.
	bool		TryModifyAllShaders;
	DWORD		VSSeparationUpdateMode;
	DWORD		VertexShaderModificationMethod;
	bool		ModifyIncorrectProjectionShaders;
	bool		AlwaysUseDefaultProjectionMatrixForVS;

	// RT & DS
	bool		CreateOneComponentRTInMono;
	bool		CreateSquareRTInMono;
	bool		CreateSquareDSInMono;
	bool		CreateRTThatLessThanBBInMono;
	bool		CreateDSThatLessThanBBInMono;
	bool		CreateBigSquareRTInStereo;
	bool		CreateBigSquareDSInStereo;
	bool		DisableNVCSTextureInWRTMode;

	DWORD		RenderToRightInMono;
	DWORD		GameSpecific;
	bool		HideAdditionalAdapters;
	bool		MonoFixedPipeline;
	DWORD		MonoFixedPipelineCheckingMethodIndex;
	bool		MonoDrawFromMemory;
	bool		MonoRHWPipeline;
	DWORD		MonoRHWCheckingMethodIndex;
	bool		RenderNonMatrixShadersInMono;
	bool		RenderIncorrectProjectionShadersInMono;
	bool		DX10MonoNonIndexedDraw;
	DWORD		RHWModificationMethod;
	bool		UseSimpleStereoProjectionMethod;

	// VS Matrix analyzing
	bool		SkipCheckOrthoMatrix;
	bool		CheckOnlyProjectionMatrix;
	bool		CheckExistenceInverseMatrix;
	bool		CheckShadowMatrix;
	bool		CheckInverseLR;

	bool		FixNone16x9TextPosition;
	FLOAT		ScaleSeparationForSmallViewPorts;

	// Auto Focus variables
	INT			SearchFrameSizeX;
	INT			SearchFrameSizeY;
	FLOAT		ShiftSpeed;						// autofocus follow speed (UpdateAutofocus's followSpeed)
	FLOAT		Max_ABS_rZPS;					// legacy: still read from old configs, no longer used. Depth assist's floor
												// is the near-plane one (ConvergenceFloorFromNearPlane), not 1 / this.
	FLOAT		FrameYCoordinate;
	// Per game: whether depth assist and the laser sight may read the game's depth buffer (DX9 creates it as a
	// sampleable depth texture, DX11 copies it, Vulkan adds sampled usage and reduces it). Off, the colour correlator
	// is their only source.
	bool		DepthAssistDepthBuffer;

	// Laser sight variables
	UINT		LaserSightIconIndex;
	TCHAR		CustomLaserSightIconPath[MAX_PATH];
	FLOAT		LaserSightXCoordinate;
	FLOAT		LaserSightYCoordinate;
	
	HotKeyInfo  HotKeyList[MAX_EVENTS];
	DataInput	Input;
	WizardKeyInfo WizKeyInfo;
	
	BOOL MakeScreenshot;
	TCHAR MakeScreenshotPath[MAX_PATH];
	MakeScreenshotCallback MakeScreenshotCallback;

	GlobalInfo()
	{
		ZeroMemory(this, sizeof(GlobalInfo));
#ifdef ZLOG_ALLOW_TRACING
		zlog::GetSeverityPtr(&pTrace);
#endif
		Input = DataInput();
		RenderTargetCreationMode = 2;
		UseCOMWrap = true;            // Option B device/context/resource wrap.
		UseCOMWrapSwapChain = true;   // Swap-chain wrap + Present hook (4d composite needs this).
		UseCOMWrapReplay = true;      // Right-eye replay at Present (4c CB math + 4e analyzer use this).
		COMWrapEyeShift  = 0.0f;      // 0 = use the frame's separation; non-zero = override.
		DetectInverseMatrix  = false; // Per game (BaseProfile.xml).
		PatchConstantsAtDraw = false; // Per game (BaseProfile.xml).
		DisableAutoUpscale   = false; // Per game (BaseProfile.xml) — see field doc.
		DuplicateDraws   = true;      // Issue each draw twice live; false = record+replay at Present.
		DrawType = 2;
		DeviceMode = DEVICE_MODE_AUTO;
		MultiWindowsMode = MULTI_WINDOWS_MODE_AUTO;
		ScaleSeparationForSmallViewPorts = 1.0f;
		// Auto Focus variables
		SearchFrameSizeX = 512;
		SearchFrameSizeY = 64;
		FrameYCoordinate = 0.495f;
		ShiftSpeed		 = 1.f;
		Max_ABS_rZPS	 = 0.2f;
		DepthAssistDepthBuffer = true;
		// Laser sight variables
		LaserSightXCoordinate = 0.5f;
		LaserSightYCoordinate = 0.5f;
		// Wizard variables
		WizardWasShown	= false;
		bMatchedInBase      = false;  // flipped true in ReadProfilesRouterType on real BaseProfile.xml match
		bMatchedInCommunity = false;  // flipped true when CommunityProfile.xml match (only attempted if Base didn't)
		bMatchedInUser      = false;  // flipped true when UserProfile.xml match (always attempted; can override Base)
		EnableAutoImplicitLayer = true;   // 0.5.1: on by default. Vulkan layer only activates for profile-matched exes when this is true, so unprofiled Vulkan apps pass through unchanged. Flip to 0 in wiz3D_Config.xml to opt out.

		_tcscpy_s<40>(Language, _T("English") );

		HotKeyInfo hotKeyList[MAX_EVENTS] = 
		{
			// 0.4.3 (issue #49): moved off PrtScn (code 44) to Ctrl+F12 (code
			// 635 = Ctrl(512) + VK_F12(123)). Reporters bind PrtScn to Steam
			// / Windows + Shift S / Afterburner, so our hook stole those
			// chords. Ctrl+F12 is uncommon-enough to avoid conflicts.
			{ "Screenshot", SCREENSHOT,                                    635 },	//--- Ctrl + F12			---
			{ "ToggleStereo", TOGGLE_STEREO,                                106 },  //--- Num *					---
			// The ZPS* and StereoBase* names are legacy; they step the active preset's convergence and the game's separation.
			{ "ZPSIncrease", INCREASE_ZPS,                                  363 },  //--- Shift + Num +	convergence x 1.02	---
			{ "ZPSDecrease", DECREASE_ZPS,                                  365 },  //--- Shift + Num -	convergence / 1.02	---
			{ "StereoBaseIncrease", INCREASE_STEREOBASE,                    107 }, 	//--- Num +	separation + 0.25%	---
			{ "StereoBaseDecrease", DECREASE_STEREOBASE,                    109 }, 	//--- Num -	separation - 0.25%	---
			// 0.4.3: SwapEyes hotkey binding removed from the shipped table.
			// The Config.xml <SwapEyes Value="0|1"/> still controls the
			// per-install default -- that's the right place to set it once
			// for a given panel. The hotkey was an iZ3D-era quick-fix for
			// shutter-glass orientation; modern panels (SR, SBS, HD3D)
			// have a fixed per-output eye convention, so a runtime toggle
			// isn't needed. Keeping 0 here reserves the slot without a
			// keybinding.
			{ "SwapEyes", SWAP_EYES,                                          0 },
			{ "SetPreset1", SET_PRESET_1,                                   103 },	//--- Num 7	base convergence	---
			{ "SetPreset2", SET_PRESET_2,                                   104 },	//--- Num 8	half convergence	---
			{ "SetPreset3", SET_PRESET_3,                                   105 },	//--- Num 9	double convergence	---
			{ "ToggleAutoFocus", TOGGLE_AUTOFOCUS,                          111 },	//--- Num /	cycle depth assist	---
			{ "ToggleLaserSight", TOGGLE_LASER_SIGHT,                       623 },	//--- Ctrl + Num /			---
			{ "ToggleWizard", TOGGLE_WIZARD,                                362 },	//--- Shift + Num*			---
			{ "ToggleFPS", TOGGLE_FPS,                                      0 },	//---           			---
			{ "ToggleHotkeysOSD", TOGGLE_HOTKEY,						    368 },	//--- Shift + F1 (iZ3D legacy hotkey-help)	---
			{ "ToggleOSD", TOGGLE_SHOW_OSD,                                 624 },	//--- Ctrl + F1 (status strip + FPS)	---
			// 0.4.1 ShaderHunter — hotkey is itself the opt-in. Cycle/capture keys
			// only act while hunt mode is on, so Numpad 1-3 are safe to leave as
			// Numpad because games can't hit them without first entering hunt mode.
			// 0.4.3: Hunt-toggle moved from Numpad 0 to Ctrl+0 (top-row 0) because
			// Max Payne 3 (and other games) bind Numpad 0 as a gameplay key.
			// 0.5.0: Moved back to Ctrl + Numpad 0 (per user preference) -- the
			// Ctrl modifier is enough to disambiguate from gameplay-bound bare
			// Numpad 0 (games don't typically bind Ctrl+Numpad combos), and the
			// Numpad placement is ergonomically closer to the Numpad 1/2/3
			// cycle/capture keys that pair with it.
			{ "ToggleShaderHunt",  TOGGLE_SHADER_HUNT,                      608 },	//--- Ctrl + Numpad 0 enter/exit hunt mode	---
			{ "HuntPrevShader",    HUNT_PREV_SHADER,                         97 },	//--- Numpad 1 (hide previous CRC)	---
			{ "HuntNextShader",    HUNT_NEXT_SHADER,                         98 },	//--- Numpad 2 (hide next CRC)	---
			{ "HuntCaptureShader", HUNT_CAPTURE_SHADER,                      99 },	//--- Numpad 3 (capture current CRC)	---
			{ "HuntMonoCurrentShader", HUNT_MONO_CURRENT_SHADER,            100 },	//--- Numpad 4 (force mono + persist)	---
			{ "HuntToggleGranularity", HUNT_TOGGLE_GRANULARITY,             101 },	//--- Numpad 5 (CRC <-> Draw cycle mode)	---
			// 0.4.1 runtime profile reload: re-parse BaseProfile.xml live.
			{ "ReloadBaseProfile", RELOAD_BASE_PROFILE,                     628 },	//--- Ctrl + F5 (re-read BaseProfile.xml)	---
			{ "PresenterSleepTimeIncrease", INCREASE_PRESENTER_SLEEP_TIME,  221 },  //--- ]				        ---
			{ "PresenterSleepTimeDecrease", DECREASE_PRESENTER_SLEEP_TIME,  219 },  //--- [				        ---
			{ "PresenterFlushTimeIncrease", INCREASE_PRESENTER_FLUSH_TIME,	186 },  //--- ;				        ---
			{ "PresenterFlushTimeDecrease", DECREASE_PRESENTER_FLUSH_TIME,	76 },   //--- l				        ---
			{ "ConvergenceShiftIncrease", INCREASE_CONVERGENCE_SHIFT,       1131 },	//--- Alt + Num +	auto-convergence budget + 0.25%	---
			{ "ConvergenceShiftDecrease", DECREASE_CONVERGENCE_SHIFT,       1133 },	//--- Alt + Num -	auto-convergence budget - 0.25%	---
			{ "ConvergenceShiftIncreaseFine", INCREASE_CONVERGENCE_SHIFT_FINE, 1643 },	//--- Ctrl + Alt + Num +	retired, no-op	---
			{ "ConvergenceShiftDecreaseFine", DECREASE_CONVERGENCE_SHIFT_FINE, 1645 },	//--- Ctrl + Alt + Num -	retired, no-op	---
#ifndef FINAL_RELEASE
			{ "ZNearIncrease", INCREASE_ZNEAR,                              875 },	//--- Ctrl + Shift + Num +  ---
			{ "ZNearDecrease", DECREASE_ZNEAR,                              877 },	//--- Ctrl + Shift + Num -  ---
			{ "MultiplierIncrease", INCREASE_MULTIPLIER,                    619 }, 	//--- Ctrl + Num +			---
			{ "MultiplierDecrease", DECREASE_MULTIPLIER,                    621 }, 	//--- Ctrl + Num 	-		---
			{ "ShowDebugInfo", SWITCH_DEBUG_INFO_PAGE,                      618 },	//--- Ctrl + *		        ---
#endif
		};
#if _DEBUG
		for (int i = 0; i < MAX_EVENTS; i++)
		{
			_ASSERT((EventId)i == hotKeyList[i].id);
		}
#endif
		memcpy(HotKeyList, hotKeyList, sizeof(HotKeyList));
	}
};

#ifndef FINAL_RELEASE
#define GET_DEBUG_VALUE(x)	x
#else
#define GET_DEBUG_VALUE(x)	0
#endif

extern S3DAPI_API GlobalInfo _gInfo;

extern GlobalInfo& gInfo;

// you should declare gInfo in project
//GlobalInfo& gInfo = _gInfo;

// The per-frame stereo record and the helpers backends share (wiz3d::stereo).
#include "StereoFrame.h"

#define	USE_MULTI_THREAD_PRESENTER			(gData.ShutterMode == SHUTTER_MODE_MULTITHREADED)
#define	USE_MULTI_DEVICE_PRESENTER			(gData.ShutterMode == SHUTTER_MODE_MULTIDEVICE)
#define	USE_ATI_PRESENTER					(gData.ShutterMode == SHUTTER_MODE_ATIQB)
#define	USE_UM_PRESENTER_D3D9				(gData.ShutterMode == SHUTTER_MODE_UMHOOK_D3D9)
#define	USE_UM_PRESENTER_D3D9EX				(gData.ShutterMode == SHUTTER_MODE_UMHOOK_D3D9EX)
#define	USE_UM_PRESENTER					(USE_UM_PRESENTER_D3D9 || USE_UM_PRESENTER_D3D9EX)
#define	USE_SIMPLE_PRESENTER				(gData.ShutterMode == SHUTTER_MODE_SIMPLE)
#define USE_IZ3DKMSERVICE_PRESENTER			(gData.ShutterMode == SHUTTER_MODE_IZ3DKMSERVICE)
#define	IS_SHUTTER_OUTPUT					(gInfo.OutputCaps & odShutterMode)

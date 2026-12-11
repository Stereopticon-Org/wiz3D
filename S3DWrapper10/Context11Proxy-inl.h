/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// What the Context11Proxy files share, as DX9's BaseStereoRenderer-inl.h does for its renderer files: the includes, the
// slot maxima, the frame state of the matrix detector and the shift helpers more than one file calls.

#pragma once

#include "Context11Proxy.h"
#include "../Shared/StereoMatrix.h"
#include "Device11Proxy.h"
#include "Texture2D11Proxy.h"
#include "RTV11Proxy.h"
#include "DSV11Proxy.h"
#include "Buffer11Proxy.h"
#include "SRV11Proxy.h"
#include "UAV11Proxy.h"
#include "Texture1D11Proxy.h"
#include "Texture3D11Proxy.h"
#include "proxy_factory.h"     // TryUnwrap* helpers
#include "EyeUnwrap11.h"       // the per-eye unwrap rules, shared with the deferred-context twin
#include "DeferredContext11.h" // command-list pairs
#include "AdapterFunctions.h"  // DDILog
#include "..\S3DAPI\ShaderProfileData.h"  // g_ProfileData matrix declarations
#include "SpriteDepth11.h"     // ClipSpaceSprites 3: the sprite-depth plan
#include "FixedDepth11.h"      // 0.5.0 <FixedDepth/> + <DepthFromCB/> primitives
#include "ShiftUV11.h"         // 0.5.0 <ShiftUV/> primitive
#include "RightRecorder11.h"   // BatchRightEye
#include "GpuTimer11.h"        // CollectDebugInformation: GPU time of our work
#include "SceneDepth11.h"      // the scene's depth for depth assist and the crosshair
#include <d3dcompiler.h>       // D3DDisassemble: the UAV slots a compute shader reads
#include <atomic>
#include <cctype>
#include <sstream>
#include <set>
#include <mutex>

// Slot-count maxima now live on Context11Proxy (see the header) so the
// eye-tracking arrays and the unwrap temporaries stay the same size.
using wiz3d::Context11Proxy;
static constexpr UINT kMaxSRVs       = Context11Proxy::kMaxSRVs;
static constexpr UINT kMaxSamplers   = Context11Proxy::kMaxSamplers;
static constexpr UINT kMaxCBs        = Context11Proxy::kMaxCBs;
static constexpr UINT kMaxRTVs       = Context11Proxy::kMaxRTVs;
static constexpr UINT kMaxUAVs       = Context11Proxy::kMaxUAVs;
static constexpr UINT kMaxVBs        = Context11Proxy::kMaxVBs;
static constexpr UINT kMaxSOBuffers  = Context11Proxy::kMaxSOBuffers;
static constexpr UINT kMaxClassInst  = Context11Proxy::kMaxClassInst;

namespace wiz3d
{

// A matrix in a constant buffer the right eye shifts (ApplyTargetedEyeShiftToCB). Each register is 16 bytes (4 floats).
// Non-transposed (HLSL row_major): the matrix spans 4 consecutive registers row by row. Transposed (HLSL default
// column_major): the same 4 registers column by column. The forward shift is stereo::ShiftMatrix: column 0 += e times
// the w-producing column, _41 -= e * c.
struct EyeShiftMatrix
{
    DWORD matrixRegister;   // register index inside CB
    BOOL  matrixIsTransposed;
    // Set for matrices declared <Inverse Value="1"/> in BaseProfile.xml: the CB
    // holds P^-1 (deferred passes reconstructing position), not P.
    BOOL  matrixIsInverse;
    // Recalled from the buffer instead of confirmed by the bound shader, so the
    // contents get a shape check before we trust them.
    BOOL  matrixFromLearned;
    // >= 0: not a matrix but a camera view's x translation, this component of matrixRegister, moved by -viewSign * the
    // eye offset (ViewMatrices).
    int   viewComponent = -1;
    float viewSign = 0.f;
    // The viewport is folded in (ViewportMatrices): world to pixel, or pixel to world with matrixIsInverse.
    bool  viewport = false;
};

// A tracked binding holds a reference, as the runtime does for a bound object (new one taken before the old dropped).
template<class T> static void HoldRef(T*& slot, T* p)
{
    if (p) p->AddRef();
    if (slot) slot->Release();
    slot = p;
}
template<class T> static void DropRef(T*& slot)
{
    if (slot) { slot->Release(); slot = nullptr; }
}

// CollectDebugInformation: adds the ticks spent in its scope to a FrameTiming part; does nothing otherwise.
struct ScopedTicks
{
    LONGLONG* acc;
    LARGE_INTEGER t0;
    explicit ScopedTicks(LONGLONG& part) : acc(gInfo.CollectDebugInformation ? &part : nullptr) { if (acc) QueryPerformanceCounter(&t0); }
    ~ScopedTicks() { if (acc) { LARGE_INTEGER t1; QueryPerformanceCounter(&t1); *acc += t1.QuadPart - t0.QuadPart; } }
};

// <BatchRightEye>: a state set the game makes reaches the right eye's recorder too (kept only while it records).
#define MIRROR(CALL)  do { if (m_mirror) m_mirror->CALL; } while (0)
#define MIRROR1(CALL) do { if (m_mirror1) m_mirror1->CALL; } while (0)

// The frame state the files share, defined in Context11Proxy.cpp.
extern float s_camP00;
extern unsigned s_camP00Frame;
extern bool  s_uiProjectionParallax;
extern unsigned s_lightOnlyKept;
extern std::map<int, std::pair<unsigned, float>> s_cleanP00Votes;
extern float    s_sceneP00;
extern float    s_referenceP00;
extern float    s_sceneZRow[2];
extern unsigned s_sceneZRowFrame;
extern unsigned s_sceneP00Votes, s_cleanP00Total;
extern unsigned s_frameId;
extern wiz3d::StereoMatrixState s_mat;

// Helpers more than one file calls: the profile and CRC lookups and the shift math (Context11Proxy_Main.cpp,
// Context11Proxy_Utils.cpp).
void  ClearBlockTargets();   // the per-frame union of ring block targets (SyncBoundConstants)
DWORD BoundShaderCRC(Device11Proxy* parent, void* shader);
float ProfileShaderMultiplier(Device11Proxy* parent, void* vs);
// Per-shader ConvergenceShift from the active profile (<VertexShader CRC=... ConvergenceShift="...">).
// Returns 0 when no profile entry applies, matching DX9's m_CurrentConvergenceShift reset default.
float ProfileShaderConvergenceShift(Device11Proxy* parent, void* vs);
// The convergence of a draw whose vertex shader is vs: stereo::ShaderConvergence of the frame's convergence and the
// shader's profile ConvergenceShift (the frame's when it has none).
float ResolveShaderConvergence(Device11Proxy* parent, void* vs);
bool  ZRowOf(const float* f, bool transposed, float& m22, float& m23);
bool  CameraFamily(const float* f, bool transposed);
// The forward shift x += eyeShift * (w - conv) on each target, the exact inverse on each unprojection, the camera offset
// on each view translation.
void  ApplyTargetedEyeShiftToCB(unsigned char* data, size_t byteCount,
                                float eyeShift,
                                float conv,
                                const std::vector<EyeShiftMatrix>& matrices,
                                unsigned* outShifted = nullptr,
                                unsigned* outRejected = nullptr,
                                unsigned* outInvPatched = nullptr,
                                const void* srcBuffer = nullptr);

} // namespace wiz3d

/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The scene's depth for depth assist and the crosshair (docs\stereo_controls_migration_plan.md, "Depth readback"):
// which of the game's left depth targets holds the scene, one copy of it a frame taken where the scene ends, the depth
// map that turns its stored values into inverse distance, a compute reduction to the 64 x 36 grid of
// Shared\DepthSource.h and its readback a few frames later without a stall. One per immediate Context11Proxy; every
// call is on the game's render thread through the immediate context, the left (game) eye only. HudSceneDepth reads the
// same copy (CopyOf). Its frames are one swap chain's presents (Drive): a device with two swap chains reads its scene
// at the presents of one of them only.
//
// Header-only: the wrapper's sources are compiled by DX10SharedLibrary, whose project names each file.

#pragma once

#include <d3d11.h>
#include <d3dcompiler.h>
#include <chrono>
#include <future>
#include <string>
#include <string.h>
#include "ProfileFeature.h"            // FeatureLog, StereoState.h
#include "..\Shared\DepthSource.h"

namespace wiz3d
{

// The shader view of a depth texture's typeless format; UNKNOWN = not readable.
inline DXGI_FORMAT DepthViewFormat(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R24G8_TYPELESS:    return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32_TYPELESS:      return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R16_TYPELESS:      return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    default:                            return DXGI_FORMAT_UNKNOWN;
    }
}

// A typed depth format's typeless family, which a copy of it can be made in and read from; others as they are.
inline DXGI_FORMAT DepthTypeless(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_D24_UNORM_S8_UINT:    return DXGI_FORMAT_R24G8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT:            return DXGI_FORMAT_R32_TYPELESS;
    case DXGI_FORMAT_D16_UNORM:            return DXGI_FORMAT_R16_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32G8X24_TYPELESS;
    default:                               return f;
    }
}

// Whether this game's depth buffer may be read for depth assist and the crosshair: the profile's
// DepthAssistDepthBuffer. Off, the correlator is the only source.
inline bool SceneDepthAllowedByProfile()
{
    return gInfo.DepthAssistDepthBuffer;
}

// One read-back grid and what it was taken with.
struct SceneDepthSample
{
    float               cells[stereo::kDepthGridMaxCells];   // kDepthGridWidth x kDepthGridHeight, row 0 the top
    float               skyInvW;                             // SkyInvW of the map at the buffer's clear depth
    stereo::DepthMap    map;                                 // stored depth -> invW, viewport depth range included
    float               minZ, maxZ;                          // the viewport depth range map includes
    stereo::StereoFrame frame;                               // the frame the depth was drawn in
    unsigned            frameId;                             // SceneDepth11's frame count at the reduction
};

class SceneDepth11
{
public:
    // Why the depth buffer is not this frame's source (kDelivering: it is).
    enum Why
    {
        kDelivering, kOff, kProfileOff, kRecordReplay, kFeatureLevel, kNoSceneDepth, kNoZRow, kCopyFailed,
        kShaderPending, kShaderFailed, kBusy, kNoUsableDepth, kOtherChain, kWhyCount
    };
    static const char* WhyText(Why w)
    {
        static const char* const k[kWhyCount] = {
            "delivering", "depth assist and the laser sight are off", "the profile turns the depth buffer off",
            "record/replay mode (DuplicateDraws=0) tracks no depth target", "feature level below 11_0 (no compute)",
            "no present-sized readable depth target took draws this frame", "no scene projection z row",
            "the depth copy could not be made", "the reduction shader is compiling", "the reduction shader failed",
            "every readback slot is still in flight", "its samples read no depth nearer than the sky",
            "it is read at another swap chain's presents" };
        return (unsigned)w < (unsigned)kWhyCount ? k[w] : "?";
    }

    explicit SceneDepth11(ID3D11Device* dev) : m_dev(dev) {}   // the immediate context's device; it outlives this

    ~SceneDepth11()
    {
        ResetFrame();
        for (Shader& s : m_cs)
        {
            if (!s.done && s.job.valid()) { const Compiled& c = s.job.get(); if (c.code) c.code->Release(); }   // waits
            if (s.cs) s.cs->Release();
        }
        for (Slot& s : m_slots) if (s.buf) s.buf->Release();
        if (m_gridUAV) m_gridUAV->Release();
        if (m_grid) m_grid->Release();
        if (m_cb) m_cb->Release();
        ReleaseCopy();
    }

    // The swap chain whose presents end this class's frames: EndOfFrame before its composite, BeginFrame after its
    // present. Every presenting chain calls this once per present (SwapChain11Proxy::DepthAssistFrame); true = it drives.
    // The first to present drives; another takes over when the driver has not presented for kDriverAbsent of the
    // others' presents, or has gone kDriverIdle of its frames without a usable sample while the depth is wanted (the
    // scene is in another chain's back buffer). The other chains' presents change nothing here.
    bool Drive(const void* chain)
    {
        ++m_presentsSeen;
        if (m_driver != chain)
        {
            const unsigned sinceUsable = m_frameCount - (m_lastUsableFrame > m_driverSince ? m_lastUsableFrame : m_driverSince);
            const bool absent = !m_driver || m_presentsSeen - m_driverPresent > kDriverAbsent;
            if (!absent && !(m_wanted && sinceUsable > kDriverIdle)) return false;
            FeatureLog("  SceneDepth: swap chain %p reads the scene depth now (was %p, %s)\n", chain, m_driver,
                       !m_driver ? "none" : absent ? "not presenting" : "no usable depth at its presents");
            m_driver = chain;
            m_driverSince = m_frameCount;
        }
        m_driverPresent = m_presentsSeen;
        return true;
    }
    // Whether a present of this chain ends the frame (Context11Proxy::EndFrame): the driver's, or any while none drives.
    bool DrivenBy(const void* chain) const { return !m_driver || m_driver == chain; }
    // A swap chain going away (its destructor).
    void ReleaseDriver(const void* chain) { if (m_driver == chain) m_driver = nullptr; }

    // At each frame's start (Context11Proxy::EndFrame): the gate for this frame (kDelivering = run), and whether a
    // profile feature takes the copy at a point of its own (HudSceneDepth, at its first HUD draw), which turns this
    // class's own mid-frame copy points off so the feature reads what it always read.
    void BeginFrame(Why gate, bool featureCopies)
    {
        // The frame's majority z row is the next frame's fallback.
        int best = -1;
        for (int i = 0; i < m_votes; ++i) if (best < 0 || m_vote[i].n > m_vote[best].n) best = i;
        if (best >= 0) { m_prevVote = m_vote[best]; m_prevVoteFrame = m_frameCount; }
        LogFrame();
        ResetFrame();
        ++m_frameCount;
        m_wanted = gate == kDelivering;
        m_why = m_wanted ? kNoSceneDepth : gate;
        m_featureCopies = featureCopies;
        if (!m_wanted) for (Slot& s : m_slots) s.pending = false;   // a readback from before is never handed out late
        // The copy is the size of the game's depth buffer: given back after a while unused.
        if (m_wanted || m_copiedFrame + 1 >= m_frameCount) m_idleFrames = 0;
        else if (++m_idleFrames == kIdleRelease) ReleaseCopy();
    }

    bool Wanted() const { return m_wanted; }
    Why  WhyNot() const { return m_why == kDelivering && m_reduced && !Delivering() ? kNoUsableDepth : m_why; }

    // The left depth target now bound (null: none) and the presented size.
    void OnTargets(ID3D11DepthStencilView* dsv, UINT presentW, UINT presentH)
    {
        m_bound = -1;
        if (!m_wanted || !dsv) return;
        if (dsv != m_lastDsv)
        {
            dsv->AddRef();
            if (m_lastDsv) m_lastDsv->Release();
            m_lastDsv = dsv;
            m_lastIdx = Classify(dsv, presentW, presentH);
        }
        m_bound = m_lastIdx;
    }

    // A left draw is about to run into the bound depth target (not an overlay): counting it, and asking for the z row
    // of its camera (Context11Proxy::LeftDrawZRow) on a sample of the draws before the frame's copy.
    bool CountingScene() const { return m_wanted && m_bound >= 0; }
    bool WantsZRow() const
    {
        if (!CountingScene() || m_copied) return false;
        const unsigned n = m_cand[m_bound].draws;
        return n < 32 || (n & 15) == 0;
    }
    void OnSceneDraw(bool haveZRow, float m22, float m23, float minZ, float maxZ)
    {
        if (!CountingScene()) return;
        ++m_cand[m_bound].draws;
        m_lastMinZ = minZ; m_lastMaxZ = maxZ;
        if (haveZRow && !m_copied) Vote(m22, m23, minZ, maxZ);
    }

    // The frame's first overlay draw (back buffer, no depth test) away from the scene's depth target: the scene has ended.
    // One with that target still bound (a forward renderer's sky pass) has not.
    void OnOverlayDraw(ID3D11DeviceContext* ctx)
    {
        if (m_wanted) ++m_overlayDraws;
        if (!m_wanted || m_copied || m_featureCopies) return;
        const int b = Best();
        if (b >= 0 && m_bound != b) TakeCopy(ctx, b, "the first overlay draw");
    }

    // A depth clear of a left target, before it runs. Clearing the scene's depth after many draws is the scene's end
    // (a first-person weapon is drawn into a cleared depth buffer); the value a target is cleared to is its sky, kept per
    // target for this frame (another present-sized depth target may be cleared to the other end).
    void BeforeClear(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT flags, float depth, UINT presentW,
                     UINT presentH)
    {
        if (!m_wanted || !dsv || !(flags & D3D11_CLEAR_DEPTH)) return;
        const int i = dsv == m_lastDsv ? m_lastIdx : Classify(dsv, presentW, presentH);
        if (i < 0) return;
        if (m_clearCount < kClearNotes) m_clear[m_clearCount] = { i, m_cand[i].draws, depth, m_copied };
        ++m_clearCount;
        if (!m_copied && !m_featureCopies && i == Best() && m_cand[i].draws >= kClearCopyDraws) TakeCopy(ctx, i, "a depth clear");
        m_cand[i].clearDepth = depth;
        m_cand[i].haveClear = true;
    }

    // A left draw about to overwrite the bound scene depth target's depth over the whole view (Context11Proxy::
    // NoteSceneDepthDraw): after many draws it ends the scene as a clear does.
    void BeforeDepthOverwrite(ID3D11DeviceContext* ctx)
    {
        if (!m_wanted || m_bound < 0) return;
        if (m_clearCount < kClearNotes) m_clear[m_clearCount] = { m_bound, m_cand[m_bound].draws, -1.f, m_copied };
        ++m_clearCount;
        if (!m_copied && !m_featureCopies && m_bound == Best() && m_cand[m_bound].draws >= kClearCopyDraws)
            TakeCopy(ctx, m_bound, "a depth-overwriting draw");
    }

    // HudSceneDepth's copy: the shader view of a copy of scene made this frame, now unless one of it already was; null
    // when none can be made. ctx is the context the feature issues on (BatchRightEye's recorder inside a right draw).
    // The view lasts until a copy of a texture of another size or format; depth assist reads the same copy.
    ID3D11ShaderResourceView* CopyOf(ID3D11DeviceContext* ctx, ID3D11Texture2D* scene)
    {
        if (!scene) return nullptr;
        if (!(m_copied && m_copySrc == scene))
        {
            if (!EnsureCopy(scene)) return nullptr;
            ctx->CopyResource(m_copyTex, scene);
            m_copied = true;
            m_copySrc = scene;
            m_copiedFrame = m_frameCount;
            m_copyPoint = "a profile feature";
            int idx = -1;
            for (int i = 0; i < m_cands && idx < 0; ++i) if (m_cand[i].tex == scene) idx = i;
            m_haveMap = m_wanted && FrameDepthMap(idx, m_copyMap, m_copyMinZ, m_copyMaxZ, m_copySky);
        }
        return m_copySRV;
    }

    // Once per presented frame of the driving swap chain (Drive), before its composite, on the immediate context
    // (SwapChain11Proxy::DepthAssistFrame): the end-of-frame copy when no copy point was reached, this frame's reduction, and the newest readback the GPU
    // has finished. true = out holds a sample not handed out before. Nothing at all while not wanted.
    bool EndOfFrame(ID3D11DeviceContext* ctx, const stereo::StereoFrame& frame, SceneDepthSample& out)
    {
        m_reduced = false;
        if (!m_wanted || !ctx) return false;
        if (!m_copied)
        {
            const int b = Best();
            if (b >= 0) TakeCopy(ctx, b, "the frame's end");
        }
        if (m_copied && m_haveMap) Reduce(ctx, frame);
        else if (m_copied) m_why = kNoZRow;
        const bool got = Poll(ctx, out);
        if (m_reduced)
        {
            m_why = kDelivering;
            if (!m_firstReduceFrame) m_firstReduceFrame = m_frameCount;
        }
        return got;
    }

    // What the caller made of the sample EndOfFrame handed out: usable = a nearest or aim value came of it (not all sky,
    // not empty). maxInvW (the grid's largest cell) and skyInvW go to the log, once, when the samples have stopped being
    // usable for long enough that the correlator steps in.
    void NoteSample(bool usable, float maxInvW, float skyInvW)
    {
        if (usable) { m_lastUsableFrame = m_frameCount; m_loggedUnusable = false; return; }
        if (m_loggedUnusable || m_frameCount - m_lastUsableFrame <= kStaleFrames) return;
        m_loggedUnusable = true;
        FeatureLog("  SceneDepth: the depth buffer's samples read no depth nearer than the sky (largest cell invW %.4g,"
                   " sky at or below %.4g); the correlator stands in until they do\n", maxInvW, skyInvW);
    }

    // The depth buffer serves this frame: reduced now, and either giving usable samples or still within the first
    // readbacks' latency. The correlator stays idle while it does.
    bool Delivering() const
    {
        return m_reduced && (m_frameCount - m_lastUsableFrame <= kStaleFrames ||
                             m_frameCount - m_firstReduceFrame <= kStaleFrames);
    }

private:
    static const int      kCandidates    = 4;    // present-sized depth targets told apart in one frame
    static const int      kVotes         = 4;    // z rows told apart in one frame
    static const int      kSlots         = 4;    // readbacks in flight
    static const unsigned kClearCopyDraws = 100; // draws into the scene depth before a clear of it ends the scene
    static const unsigned kReadbackAge   = 2;    // frames before a readback is tried
    static const unsigned kStaleFrames   = 8;    // frames without a usable sample before the correlator steps in
    static const unsigned kIdleRelease   = 300;  // frames unused before the copy is given back
    static const unsigned kDriverAbsent  = 30;   // other chains' presents without the driver's before another drives
    static const unsigned kDriverIdle    = 120;  // the driver's frames without a usable sample before another drives

    // A present-sized depth target this frame, its draws and the value it was cleared to this frame (its sky).
    struct Candidate { ID3D11Texture2D* tex; unsigned draws; float clearDepth; bool haveClear; };
    struct ZVote { float m22, m23, minZ, maxZ; unsigned n; };
    struct Compiled { ID3DBlob* code = nullptr; HRESULT hr = E_FAIL; std::string err; };
    struct Shader { std::shared_future<Compiled> job; bool done = false; ID3D11ComputeShader* cs = nullptr; };
    struct Slot
    {
        ID3D11Buffer*       buf = nullptr;
        bool                pending = false;
        unsigned            frameId = 0;
        stereo::StereoFrame frame = {};
        stereo::DepthMap    map = {};
        float               minZ = 0.f, maxZ = 1.f;
        float               sky = 0.f;
    };

    ID3D11Device*           m_dev;
    bool                    m_wanted = false, m_featureCopies = false;
    Why                     m_why = kOff;
    unsigned                m_frameCount = 1;
    // This frame's candidates (each held) and the bound one; the last DSV classified (held) and its candidate.
    Candidate               m_cand[kCandidates] = {};
    int                     m_cands = 0, m_bound = -1;
    ID3D11DepthStencilView* m_lastDsv = nullptr;
    int                     m_lastIdx = -1;
    // The cameras of the scene draws before the copy, by z row and viewport depth range.
    ZVote                   m_vote[kVotes] = {};
    int                     m_votes = 0;
    ZVote                   m_prevVote = {};
    unsigned                m_prevVoteFrame = 0;
    float                   m_lastMinZ = 0.f, m_lastMaxZ = 1.f;
    // The swap chain whose presents end the frames (Drive): compared only, never dereferenced; released by its destructor.
    const void*             m_driver = nullptr;
    unsigned                m_presentsSeen = 0, m_driverPresent = 0, m_driverSince = 0;
    // The copy: one a frame, of m_copySrc (a pointer only compared within the frame, while its holder keeps it).
    ID3D11Texture2D*        m_copyTex = nullptr;
    ID3D11ShaderResourceView* m_copySRV = nullptr;
    D3D11_TEXTURE2D_DESC    m_copyDesc = {};
    bool                    m_copied = false, m_haveMap = false;
    ID3D11Texture2D*        m_copySrc = nullptr;
    unsigned                m_copiedFrame = 0, m_idleFrames = 0;
    // CollectDebugInformation (LogFrame): this frame's copy point, the scene depth's draws at it, the depth clears
    // of present-sized targets in order (depth < 0: an overwriting draw) and the overlay draws.
    static const int        kClearNotes = 6;
    static const unsigned   kLogFrames  = 300;
    struct ClearNote { int cand; unsigned draws; float depth; bool afterCopy; };
    const char*             m_copyPoint = "none";
    unsigned                m_copyDraws = 0, m_overlayDraws = 0;
    ClearNote               m_clear[kClearNotes] = {};
    int                     m_clearCount = 0;
    stereo::DepthMap        m_copyMap = {};
    float                   m_copyMinZ = 0.f, m_copyMaxZ = 1.f;   // the viewport depth range m_copyMap includes
    float                   m_copySky = 0.f;
    // The reduction and its readback ring.
    Shader                  m_cs[2];   // single-sampled, multisampled (sample 0)
    ID3D11Buffer*           m_cb = nullptr;
    ID3D11Buffer*           m_grid = nullptr;
    ID3D11UnorderedAccessView* m_gridUAV = nullptr;
    bool                    m_bufFailed = false;
    Slot                    m_slots[kSlots];
    bool                    m_reduced = false;
    unsigned                m_lastUsableFrame = 0, m_firstReduceFrame = 0;
    bool                    m_loggedUnusable = false;

    // CollectDebugInformation, every kLogFrames frames: where the frame's copy was taken and what was drawn and cleared
    // around it (a game that clears its depth for a first-person weapon, or draws an overlay early, shows here).
    void LogFrame()
    {
        if (!gInfo.CollectDebugInformation || !m_wanted || m_frameCount % kLogFrames) return;
        char cands[256] = "", clears[320] = "";
        size_t n = 0;
        for (int i = 0; i < m_cands && n < sizeof(cands) - 1; ++i)
        {
            const int w = m_cand[i].haveClear
                ? _snprintf_s(cands + n, sizeof(cands) - n, _TRUNCATE, "%s#%d %u draws, cleared to %g", i ? "; " : "", i, m_cand[i].draws, m_cand[i].clearDepth)
                : _snprintf_s(cands + n, sizeof(cands) - n, _TRUNCATE, "%s#%d %u draws, not cleared", i ? "; " : "", i, m_cand[i].draws);
            if (w < 0) break;
            n += (size_t)w;
        }
        n = 0;
        for (int i = 0; i < m_clearCount && i < kClearNotes && n < sizeof(clears) - 1; ++i)
        {
            const int w = m_clear[i].depth < 0.f
                ? _snprintf_s(clears + n, sizeof(clears) - n, _TRUNCATE, "%s#%d after %u draws by a draw%s", i ? "; " : "", m_clear[i].cand,
                              m_clear[i].draws, m_clear[i].afterCopy ? " (after the copy)" : "")
                : _snprintf_s(clears + n, sizeof(clears) - n, _TRUNCATE, "%s#%d after %u draws to %g%s", i ? "; " : "", m_clear[i].cand,
                              m_clear[i].draws, m_clear[i].depth, m_clear[i].afterCopy ? " (after the copy)" : "");
            if (w < 0) break;
            n += (size_t)w;
        }
        const int b = Best();
        FeatureLog("  SceneDepth frame %u: copy at %s, after %u draws into the scene depth (#%d, %u by the frame's end)%s | depth "
                   "targets: %s | depth clears and overwriting draws %d: %s | overlay draws %u\n", m_frameCount, m_copied ? m_copyPoint : "none", m_copyDraws, b,
                   b >= 0 ? m_cand[b].draws : 0u, m_copied && !m_haveMap ? " (no depth map)" : "", cands[0] ? cands : "none",
                   m_clearCount, clears[0] ? clears : "none", m_overlayDraws);
    }

    void ResetFrame()
    {
        m_copyPoint = "none";
        m_copyDraws = 0;
        m_clearCount = 0;
        m_overlayDraws = 0;
        for (int i = 0; i < m_cands; ++i) if (m_cand[i].tex) m_cand[i].tex->Release();
        m_cands = 0;
        m_bound = -1;
        if (m_lastDsv) { m_lastDsv->Release(); m_lastDsv = nullptr; }
        m_lastIdx = -1;
        m_votes = 0;
        m_copied = m_haveMap = false;
        m_copySrc = nullptr;
    }

    void ReleaseCopy()
    {
        if (m_copySRV) { m_copySRV->Release(); m_copySRV = nullptr; }
        if (m_copyTex) { m_copyTex->Release(); m_copyTex = nullptr; }
        m_copyDesc = {};
    }

    // The scene candidate a depth view writes, -1 = none: a present-sized 2D depth texture, single or multisampled, in a
    // format a copy can be read in.
    int Classify(ID3D11DepthStencilView* dsv, UINT presentW, UINT presentH)
    {
        if (!presentW || !presentH) return -1;
        ID3D11Resource* res = nullptr;
        dsv->GetResource(&res);
        ID3D11Texture2D* tex = nullptr;
        if (res) { res->QueryInterface(__uuidof(ID3D11Texture2D), (void**)&tex); res->Release(); }
        if (!tex) return -1;
        int idx = -1;
        for (int i = 0; i < m_cands && idx < 0; ++i) if (m_cand[i].tex == tex) idx = i;
        if (idx < 0)
        {
            D3D11_TEXTURE2D_DESC d = {};
            tex->GetDesc(&d);
            if (d.Width == presentW && d.Height == presentH && d.ArraySize == 1 &&
                DepthViewFormat(DepthTypeless(d.Format)) != DXGI_FORMAT_UNKNOWN && m_cands < kCandidates)
            {
                idx = m_cands++;
                m_cand[idx] = { tex, 0u, 0.f, false };   // the reference moves here
                tex = nullptr;
            }
        }
        if (tex) tex->Release();
        return idx;
    }

    int Best() const
    {
        int b = -1;
        for (int i = 0; i < m_cands; ++i)
            if (m_cand[i].draws && (b < 0 || m_cand[i].draws > m_cand[b].draws)) b = i;
        return b;
    }

    void Vote(float m22, float m23, float minZ, float maxZ)
    {
        for (int i = 0; i < m_votes; ++i)
        {
            ZVote& v = m_vote[i];
            if (fabsf(v.m22 - m22) <= 1e-4f * (1.f + fabsf(m22)) && fabsf(v.m23 - m23) <= 1e-3f * fabsf(m23) &&
                v.minZ == minZ && v.maxZ == maxZ)
            { ++v.n; return; }
        }
        if (m_votes < kVotes) m_vote[m_votes++] = { m22, m23, minZ, maxZ, 1u };
    }

    // The map for this frame's copy of candidate idx (-1: a texture that is none): the z row most of the scene draws so far
    // were drawn with, else last frame's, else the core's scene camera (stereo::SceneZRow) at the last scene draw's
    // viewport. None: the frame has no depth map and the depth buffer is not this frame's source (never a guessed near
    // plane). minZ, maxZ: the viewport depth range out is composed with.
    bool FrameDepthMap(int idx, stereo::DepthMap& out, float& minZ, float& maxZ, float& sky)
    {
        int best = -1;
        for (int i = 0; i < m_votes; ++i) if (best < 0 || m_vote[i].n > m_vote[best].n) best = i;
        ZVote z = {};
        if (best >= 0) z = m_vote[best];
        else if (m_prevVoteFrame && m_prevVoteFrame + 1 >= m_frameCount) z = m_prevVote;
        else if (stereo::SceneZRow(z.m22, z.m23)) { z.minZ = m_lastMinZ; z.maxZ = m_lastMaxZ; }
        else return false;
        stereo::DepthMap ofDepth;
        if (!stereo::DepthMapFromZRow(z.m22, z.m23, ofDepth) ||
            !stereo::DepthMapWithDepthRange(ofDepth, z.minZ, z.maxZ, out))
            return false;
        minZ = z.minZ;
        maxZ = z.maxZ;
        // The sky is the value this buffer was cleared to this frame; unseen (a game clearing by a draw, or not this frame),
        // the far end: depth 1 for a standard projection (m23 < 0), 0 for a reversed one, through the viewport.
        const bool cleared = idx >= 0 && idx < m_cands && m_cand[idx].haveClear;
        const float farDepth = cleared ? m_cand[idx].clearDepth : (z.m23 < 0.f ? z.maxZ : z.minZ);
        sky = stereo::SkyInvW(out, farDepth);
        return true;
    }

    bool EnsureCopy(ID3D11Texture2D* src)
    {
        D3D11_TEXTURE2D_DESC d = {};
        src->GetDesc(&d);
        if (m_copyDesc.Width == d.Width && m_copyDesc.Height == d.Height && m_copyDesc.Format == d.Format &&
            m_copyDesc.SampleDesc.Count == d.SampleDesc.Count && m_copyDesc.SampleDesc.Quality == d.SampleDesc.Quality &&
            m_copyDesc.MipLevels == d.MipLevels && m_copyDesc.ArraySize == d.ArraySize)
            return m_copySRV != nullptr;
        ReleaseCopy();
        m_copyDesc = d;   // a failed desc is not retried every draw
        D3D11_TEXTURE2D_DESC cd = d;
        cd.BindFlags = D3D11_BIND_SHADER_RESOURCE; cd.MiscFlags = 0; cd.CPUAccessFlags = 0; cd.Usage = D3D11_USAGE_DEFAULT;
        cd.Format = DepthTypeless(d.Format);   // the copy is the typeless family of a typed depth, multisampled as it is
        HRESULT hr = m_dev->CreateTexture2D(&cd, nullptr, &m_copyTex);
        if (SUCCEEDED(hr))
        {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd = {};
            sd.Format = DepthViewFormat(cd.Format);
            sd.ViewDimension = cd.SampleDesc.Count > 1 ? D3D11_SRV_DIMENSION_TEXTURE2DMS : D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MostDetailedMip = 0; sd.Texture2D.MipLevels = 1;
            hr = m_dev->CreateShaderResourceView(m_copyTex, &sd, &m_copySRV);
            if (FAILED(hr)) { m_copyTex->Release(); m_copyTex = nullptr; m_copySRV = nullptr; }
        }
        FeatureLog("  SceneDepth: scene depth %ux%u fmt %u%s -> copy hr=0x%08lX\n", d.Width, d.Height, (unsigned)d.Format,
                   d.SampleDesc.Count > 1 ? " multisampled" : "", (unsigned long)hr);
        return m_copySRV != nullptr;
    }

    // The copy for depth assist: only with a depth map to read it by.
    void TakeCopy(ID3D11DeviceContext* ctx, int idx, const char* point)
    {
        m_copyPoint = point;
        m_copyDraws = m_cand[idx].draws;
        stereo::DepthMap map;
        float minZ = 0.f, maxZ = 1.f, sky = 0.f;
        if (!FrameDepthMap(idx, map, minZ, maxZ, sky)) { m_why = kNoZRow; return; }
        if (!EnsureCopy(m_cand[idx].tex)) { m_why = kCopyFailed; return; }
        ctx->CopyResource(m_copyTex, m_cand[idx].tex);
        m_copied = m_haveMap = true;
        m_copySrc = m_cand[idx].tex;
        m_copiedFrame = m_frameCount;
        m_copyMap = map;
        m_copyMinZ = minZ;
        m_copyMaxZ = maxZ;
        m_copySky = sky;
    }

    // The reduction for the copy's kind, compiled on a worker; created here (the game's device may be single-threaded).
    ID3D11ComputeShader* ReduceShader(bool ms)
    {
        Shader& s = m_cs[ms ? 1 : 0];
        if (s.done) return s.cs;
        if (!s.job.valid())
        {
            static const char kSrc[] =
                "cbuffer wiz3D_reduce : register(b0) { float4 wiz3D_map; uint4 wiz3D_size; };\n"
                "#if WIZ3D_MS\n"
                "Texture2DMS<float> wiz3D_depth : register(t0);\n"
                "#define WIZ3D_LOAD(x, y) wiz3D_depth.Load(int2(x, y), 0)\n"
                "#else\n"
                "Texture2D<float> wiz3D_depth : register(t0);\n"
                "#define WIZ3D_LOAD(x, y) wiz3D_depth.Load(int3(x, y, 0))\n"
                "#endif\n"
                "RWStructuredBuffer<float> wiz3D_grid : register(u0);\n"
                "groupshared float wiz3D_near[256];\n"
                // One group per cell; its threads stride over every pixel of the cell. The nearest is the largest
                // invW = a + b * depth; a cell with no pixels, or nothing nearer than infinity, keeps 0.
                "[numthreads(16, 16, 1)]\n"
                "void main(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID, uint i : SV_GroupIndex)\n{\n"
                "    const uint x0 = g.x * wiz3D_size.x / wiz3D_size.z, x1 = (g.x + 1) * wiz3D_size.x / wiz3D_size.z;\n"
                "    const uint y0 = g.y * wiz3D_size.y / wiz3D_size.w, y1 = (g.y + 1) * wiz3D_size.y / wiz3D_size.w;\n"
                "    float n = 0;\n"
                "    [loop] for (uint y = y0 + t.y; y < y1; y += 16)\n"
                "        [loop] for (uint x = x0 + t.x; x < x1; x += 16)\n"
                "            n = max(n, wiz3D_map.x + wiz3D_map.y * WIZ3D_LOAD(x, y));\n"
                "    wiz3D_near[i] = n;\n"
                "    GroupMemoryBarrierWithGroupSync();\n"
                "    [unroll] for (uint s = 128; s > 0; s >>= 1)\n    {\n"
                "        if (i < s) wiz3D_near[i] = max(wiz3D_near[i], wiz3D_near[i + s]);\n"
                "        GroupMemoryBarrierWithGroupSync();\n    }\n"
                "    if (i == 0) wiz3D_grid[g.y * wiz3D_size.z + g.x] = wiz3D_near[0];\n}\n";
            s.job = std::async(std::launch::async, [ms]() {
                    Compiled r;
                    const D3D_SHADER_MACRO defs[] = { { "WIZ3D_MS", ms ? "1" : "0" }, { nullptr, nullptr } };
                    ID3DBlob* err = nullptr;
                    r.hr = D3DCompile(kSrc, sizeof kSrc - 1, "wiz3D_depthgrid", defs, nullptr, "main", "cs_5_0",
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &r.code, &err);
                    if (err) { r.err = (const char*)err->GetBufferPointer(); err->Release(); }
                    return r;
                }).share();
        }
        if (s.job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return nullptr;
        const Compiled& c = s.job.get();
        s.done = true;
        HRESULT hr = c.hr;
        if (SUCCEEDED(hr) && c.code) hr = m_dev->CreateComputeShader(c.code->GetBufferPointer(), c.code->GetBufferSize(),
                                                                     nullptr, &s.cs);
        if (FAILED(hr) && s.cs) { s.cs->Release(); s.cs = nullptr; }
        if (c.code) c.code->Release();
        FeatureLog("  SceneDepth: depth grid reduction%s hr=0x%08lX%s%s\n", ms ? " (multisampled)" : "", (unsigned long)hr,
                   c.err.empty() ? "" : ": ", c.err.c_str());
        return s.cs;
    }

    bool ReduceBuffers()
    {
        if (m_gridUAV && m_cb) return true;
        if (m_bufFailed) return false;
        const UINT cells = (UINT)stereo::kDepthGridMaxCells;
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = cells * 4; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED; bd.StructureByteStride = 4;
        HRESULT hr = m_dev->CreateBuffer(&bd, nullptr, &m_grid);
        if (SUCCEEDED(hr))
        {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
            ud.Format = DXGI_FORMAT_UNKNOWN; ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; ud.Buffer.NumElements = cells;
            hr = m_dev->CreateUnorderedAccessView(m_grid, &ud, &m_gridUAV);
        }
        if (SUCCEEDED(hr))
        {
            D3D11_BUFFER_DESC cd = {};
            cd.ByteWidth = 32; cd.Usage = D3D11_USAGE_DYNAMIC; cd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            cd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            hr = m_dev->CreateBuffer(&cd, nullptr, &m_cb);
        }
        for (Slot& s : m_slots)
        {
            if (FAILED(hr)) break;
            D3D11_BUFFER_DESC sd = {};
            sd.ByteWidth = cells * 4; sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            hr = m_dev->CreateBuffer(&sd, nullptr, &s.buf);
        }
        FeatureLog("  SceneDepth: depth grid buffers hr=0x%08lX\n", (unsigned long)hr);
        if (SUCCEEDED(hr)) return true;
        for (Slot& s : m_slots) if (s.buf) { s.buf->Release(); s.buf = nullptr; }
        if (m_cb) { m_cb->Release(); m_cb = nullptr; }
        if (m_gridUAV) { m_gridUAV->Release(); m_gridUAV = nullptr; }
        if (m_grid) { m_grid->Release(); m_grid = nullptr; }
        m_bufFailed = true;
        return false;
    }

    // The copy reduced to the grid on the immediate context, then copied to a free readback slot. The compute stage's
    // bindings at our slots are the game's again afterwards.
    void Reduce(ID3D11DeviceContext* ctx, const stereo::StereoFrame& frame)
    {
        const bool ms = m_copyDesc.SampleDesc.Count > 1;
        ID3D11ComputeShader* cs = ReduceShader(ms);
        if (!cs) { m_why = m_cs[ms ? 1 : 0].done ? kShaderFailed : kShaderPending; return; }
        if (!ReduceBuffers()) { m_why = kShaderFailed; return; }
        int slot = -1;
        for (int i = 0; i < kSlots && slot < 0; ++i) if (!m_slots[i].pending) slot = i;
        if (slot < 0) { m_why = kBusy; return; }
        D3D11_MAPPED_SUBRESOURCE map = {};
        if (FAILED(ctx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &map)) || !map.pData) { m_why = kShaderFailed; return; }
        float* f = (float*)map.pData;
        f[0] = m_copyMap.a; f[1] = m_copyMap.b; f[2] = 0.f; f[3] = 0.f;
        UINT* u = (UINT*)(f + 4);
        u[0] = m_copyDesc.Width; u[1] = m_copyDesc.Height;
        u[2] = (UINT)stereo::kDepthGridWidth; u[3] = (UINT)stereo::kDepthGridHeight;
        ctx->Unmap(m_cb, 0);

        ID3D11ComputeShader* gameCS = nullptr;
        ID3D11ClassInstance* ci[256] = {};
        UINT nci = 256;
        ID3D11Buffer* gameCB = nullptr;
        ID3D11ShaderResourceView* gameSRV = nullptr;
        ID3D11UnorderedAccessView* gameUAV = nullptr;
        ctx->CSGetShader(&gameCS, ci, &nci);
        ctx->CSGetConstantBuffers(0, 1, &gameCB);
        ctx->CSGetShaderResources(0, 1, &gameSRV);
        ctx->CSGetUnorderedAccessViews(0, 1, &gameUAV);
        const UINT keep = (UINT)-1;
        ctx->CSSetShader(cs, nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, &m_cb);
        ctx->CSSetShaderResources(0, 1, &m_copySRV);
        ctx->CSSetUnorderedAccessViews(0, 1, &m_gridUAV, &keep);
        ctx->Dispatch((UINT)stereo::kDepthGridWidth, (UINT)stereo::kDepthGridHeight, 1);
        ctx->CSSetShader(gameCS, ci, nci);
        ctx->CSSetConstantBuffers(0, 1, &gameCB);
        ctx->CSSetShaderResources(0, 1, &gameSRV);
        ctx->CSSetUnorderedAccessViews(0, 1, &gameUAV, &keep);
        if (gameCS) gameCS->Release();
        for (UINT i = 0; i < nci; ++i) if (ci[i]) ci[i]->Release();
        if (gameCB) gameCB->Release();
        if (gameSRV) gameSRV->Release();
        if (gameUAV) gameUAV->Release();

        Slot& s = m_slots[slot];
        ctx->CopyResource(s.buf, m_grid);
        s.pending = true;
        s.frameId = m_frameCount;
        s.frame = frame;
        s.map = m_copyMap;
        s.minZ = m_copyMinZ;
        s.maxZ = m_copyMaxZ;
        s.sky = m_copySky;
        m_reduced = true;
    }

    // The newest readback the GPU has finished, without waiting: a finished copy means every older one finished too, and
    // those are dropped with it.
    bool Poll(ID3D11DeviceContext* ctx, SceneDepthSample& out)
    {
        int order[kSlots], n = 0;
        for (int i = 0; i < kSlots; ++i)
        {
            if (!m_slots[i].pending || m_slots[i].frameId + kReadbackAge > m_frameCount) continue;
            int k = n++;
            for (; k > 0 && m_slots[order[k - 1]].frameId < m_slots[i].frameId; --k) order[k] = order[k - 1];
            order[k] = i;
        }
        for (int k = 0; k < n; ++k)
        {
            Slot& s = m_slots[order[k]];
            D3D11_MAPPED_SUBRESOURCE m = {};
            const HRESULT hr = ctx->Map(s.buf, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
            if (hr == DXGI_ERROR_WAS_STILL_DRAWING) continue;
            if (FAILED(hr) || !m.pData) { s.pending = false; continue; }
            memcpy(out.cells, m.pData, sizeof out.cells);
            ctx->Unmap(s.buf, 0);
            out.skyInvW = s.sky;
            out.map = s.map;
            out.minZ = s.minZ;
            out.maxZ = s.maxZ;
            out.frame = s.frame;
            out.frameId = s.frameId;
            for (Slot& o : m_slots) if (o.pending && o.frameId <= s.frameId) o.pending = false;
            return true;
        }
        return false;
    }
};

} // namespace wiz3d

/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// One swap chain's depth assist: the auto-convergence and autofocus loops (Shared\AutoConvergence.h) and the laser
// sight's aim depth (Shared\CrosshairPlacement.h), fed once per presented frame with the newest depth sample not fed
// before, and the result published for the next frame's snapshot (stereo::PublishAssistConvergence). Shared by the DX10
// and DX11 swap chains; each finds its samples (SwapChain11Proxy::DepthAssistFrame, SwapChain10Proxy).
//
// The published value is one per process, so one loop owns it: the last to have a sample, kept until it goes
// kOwnerStaleSeconds without one while another has samples, or is destroyed. Only the owner publishes; a loop of a second
// swap chain (a launcher's, a video's, another window's) neither clears nor alternates with the owner's value.
//
// Header-only: the wrapper's sources are compiled by DX10SharedLibrary, whose project names each file.

#pragma once

#include <mutex>
#include "StereoState.h"
#include "AdapterFunctions.h"   // DDILog
#include "..\Shared\AutoConvergence.h"
#include "..\Shared\CrosshairPlacement.h"

namespace wiz3d
{

// The colour correlator's frames: what each kick's strips were drawn with, by the frame index the swap chain passes
// with them, so a result arriving frames later is converted with its own frame's separation and convergence.
struct CorrelatorFrames
{
    static const unsigned kFrames = 8;
    struct Entry { stereo::StereoFrame frame; float eyeSep; unsigned index; bool valid; };
    Entry entry[kFrames] = {};

    void Note(unsigned index, const stereo::StereoFrame& frame, float eyeSep)
    {
        Entry& e = entry[index % kFrames];
        e.frame = frame; e.eyeSep = eyeSep; e.index = index; e.valid = true;
    }
    const Entry* Find(unsigned index) const
    {
        const Entry& e = entry[index % kFrames];
        return e.valid && e.index == index ? &e : nullptr;
    }
};

// One frame's new sample, by kind of source; kNoDepthSample where there is none.
struct DepthAssistInput
{
    enum Source { kNone, kDepthBuffer, kCorrelator };
    Source source      = kNone;
    float  nearestInvW = stereo::kNoDepthSample;   // auto-convergence: the nearest significant thing
    float  aimInvW     = stereo::kNoDepthSample;   // autofocus: under the centre of the screen
    float  sightInvW   = stereo::kNoDepthSample;   // the laser sight: under its own position
    // Both loops' convergence floor: for a depth-buffer sample stereo::ConvergenceFloorFromNearPlane of the near plane of
    // its map (SceneDepthSample::map with the depth range it is composed with); 0, none, for the correlator's.
    float  minConvergence = 0.f;

    // The correlator's centre disparity d (right image minus left, in pixels of an eye image eyeWidth wide), drawn with
    // right-eye clip separation eRight in this right-only backend: separation s = eRight / 2. Centre depth only, so it
    // stands for all three.
    static DepthAssistInput FromCorrelator(int disparityPx, float eRight, float convergence, float eyeWidth)
    {
        DepthAssistInput in;
        const float invW = stereo::InvWFromDisparity((float)disparityPx, stereo::DisparityRightMinusLeft, 0.5f * eRight,
                                                     convergence, eyeWidth);
        if (!stereo::IsDepthSample(invW)) return in;
        in.source = kCorrelator;
        in.nearestInvW = in.aimInvW = in.sightInvW = invW;
        return in;
    }
};

class DepthAssistLoop
{
public:
    DepthAssistLoop() { QueryPerformanceFrequency(&m_freq); }

    // An owner going away gives the published value back (the next frame renders with the manual value) and frees the
    // ownership for the next loop to have a sample.
    ~DepthAssistLoop()
    {
        Owner& o = SharedOwner();
        std::lock_guard<std::mutex> g(o.lock);
        if (o.loop != this) return;
        o.loop = nullptr;
        o.lastSample = 0;
        stereo::PublishAssistConvergence(0.f);
    }
    DepthAssistLoop(const DepthAssistLoop&) = delete;
    DepthAssistLoop& operator=(const DepthAssistLoop&) = delete;

    // Every presented frame, also when depth assist is off (the loops then reset, so switching on starts clean and
    // switching off snaps back): frame is the snapshot this frame rendered with, in its newest new sample (none: the
    // loops hold), depthWhy why the depth buffer was not the source (for the log).
    void Update(const stereo::StereoFrame& frame, const DepthAssistInput& in, const char* depthWhy)
    {
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        const float dt = m_last.QuadPart && m_freq.QuadPart
                             ? (float)((double)(now.QuadPart - m_last.QuadPart) / (double)m_freq.QuadPart) : 0.f;
        m_last = now;
        const bool owner = Own(in.source != DepthAssistInput::kNone, now.QuadPart);

        const bool assist   = frame.active && frame.depthAssist != DEPTH_ASSIST_OFF;
        const bool autoConv = assist && frame.depthAssist == DEPTH_ASSIST_AUTOCONVERGENCE;
        const bool focus    = assist && frame.depthAssist == DEPTH_ASSIST_AUTOFOCUS;
        const bool manualChanged = frame.convergenceManual != m_lastManual;
        m_lastManual = frame.convergenceManual;
        // Both loops' floor is the latest sample's (DepthAssistInput::minConvergence), held between samples as the loops
        // hold their depths: a floor that came and went with the samples would pull the target in and out on the frames
        // between them. Autofocus follows at the legacy ShiftSpeed.
        if (in.source != DepthAssistInput::kNone) m_minConvergence = in.minConvergence;
        const float ac = stereo::UpdateAutoConvergence(m_ac, autoConv, frame.separation, frame.convergenceManual,
                                                       frame.budget, m_minConvergence, in.nearestInvW, dt);
        const float af = stereo::UpdateAutofocus(m_af, focus, frame.separation, frame.convergenceManual, manualChanged,
                                                 in.aimInvW, gInfo.ShiftSpeed, m_minConvergence, dt);
        if (frame.active) stereo::UpdateAimDepth(m_aim, in.sightInvW, frame.convergence, dt);
        else m_aim.Reset();

        // Published by the owner only, once its loop has had a sample; until then the frame renders with the manual value
        // and the OSD shows the mode pending. Off, or separation or convergence not positive: the owner clears it.
        m_applied = 0.f;
        if (autoConv && m_ac.haveNear) m_applied = ac;
        else if (focus && m_af.haveRatio) m_applied = af;
        if (owner) stereo::PublishAssistConvergence(m_applied);

        if (in.source != DepthAssistInput::kNone)
        {
            m_source = in.source;
            m_nearest = in.nearestInvW;
            m_aimRaw = in.aimInvW;
        }
        if (gInfo.CollectDebugInformation && (++m_frames % 60 == 0 || in.source != m_loggedSource))
        {
            m_loggedSource = in.source;
            Log(frame, in.source, depthWhy, autoConv ? m_ac.target : focus ? m_af.target : frame.convergenceManual, owner);
        }
    }

    // The laser sight's depth: the smoothed aim, the screen plane (1 / convergence) until the first sample.
    float SightInvW(float convergence) const { return stereo::AimDepthInvW(m_aim, convergence); }
    // The aim estimate an eye's depth sample is corrected by (stereo::EyeSampleOffset).
    float AimEstimate() const { return m_aim.have ? m_aim.invW : stereo::kNoDepthSample; }

private:
    // Seconds the owner may go without a sample before a loop that has one takes the published value over.
    static constexpr double kOwnerStaleSeconds = 2.0;

    struct Owner
    {
        std::mutex             lock;
        const DepthAssistLoop* loop = nullptr;
        LONGLONG               lastSample = 0;   // QueryPerformanceCounter at the owner's last sample
    };
    static Owner& SharedOwner()
    {
        static Owner s_owner;
        return s_owner;
    }

    // This frame's say in the ownership (sample: this loop has a new sample); true = this loop publishes.
    bool Own(bool sample, LONGLONG now)
    {
        Owner& o = SharedOwner();
        std::lock_guard<std::mutex> g(o.lock);
        if (sample && o.loop != this &&
            (!o.loop || (double)(now - o.lastSample) > kOwnerStaleSeconds * (double)m_freq.QuadPart))
        {
            if (gInfo.CollectDebugInformation)
                DDILog("depth assist: loop %p publishes the convergence now (previous owner %p)\n", this, o.loop);
            o.loop = this;
        }
        if (o.loop != this) return false;
        if (sample) o.lastSample = now;
        return true;
    }

    stereo::AutoConvergenceState m_ac;
    stereo::AutofocusState       m_af;
    stereo::AimDepthState        m_aim;
    LARGE_INTEGER m_freq = {}, m_last = {};
    float    m_lastManual = 0.f, m_applied = 0.f;
    float    m_minConvergence = 0.f;   // the latest sample's floor (DepthAssistInput::minConvergence)
    // CollectDebugInformation: the last source that delivered and its values.
    int      m_source = DepthAssistInput::kNone, m_loggedSource = -1;
    float    m_nearest = stereo::kNoDepthSample, m_aimRaw = stereo::kNoDepthSample;
    unsigned m_frames = 0;

    static float Distance(float invW) { return stereo::IsDepthSample(invW) && invW > 0.f ? 1.f / invW : 0.f; }

    void Log(const stereo::StereoFrame& frame, int source, const char* depthWhy, float target, bool owner) const
    {
        static const char* const kNames[] = { "none", "depth buffer", "correlator" };
        const char* mode = !frame.active ? "stereo off" : frame.depthAssist == DEPTH_ASSIST_AUTOCONVERGENCE ? "auto-convergence"
                         : frame.depthAssist == DEPTH_ASSIST_AUTOFOCUS ? "autofocus" : "off";
        DDILog("depth assist (%s, loop %p%s): source %s%s%s | last sample from %s: nearest %.4g, aim %.4g (distance, 0 = "
               "none) | sight %.4g | target %.4g, applied %.4g (manual %.4g, floor %.4g, separation %.4g)\n", mode, this,
               owner ? ", publishes" : ", another loop publishes", kNames[source],
               source == DepthAssistInput::kDepthBuffer ? "" : "; depth buffer: ",
               source == DepthAssistInput::kDepthBuffer ? "" : (depthWhy ? depthWhy : "n/a"), kNames[m_source],
               Distance(m_nearest), Distance(m_aimRaw), Distance(SightInvW(frame.convergence)), target, m_applied,
               frame.convergenceManual, m_minConvergence, frame.separation);
    }
};

} // namespace wiz3d

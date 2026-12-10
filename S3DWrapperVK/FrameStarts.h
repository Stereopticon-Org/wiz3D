/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Where in a game's stream of submits the stereo values (the right eye's shift) may change. Pure logic, no Vulkan, so
// the standalone proof in TestsPack\VkStereoPathTest includes it as is. See StereoParams.cpp StereoParamsFlush.
//
// A frame rasterises the right eye's geometry into a depth buffer more than once (a depth prepass and the pass that
// tests against it): a change of the values between the two moves the second raster against the first, and near
// geometry fails the depth test. So a change is safe ahead of a submit only if nothing drawn after it tests against
// depth drawn before it. No single event says so (a present can come from another thread, the scene's depth is not
// the only depth a frame clears), so each candidate is judged by what followed it in the frames before:
//
//   candidate  a doubled depth image, at each submit that clears it whole ahead of that submit's own draws on it. The
//              change would go ahead of that submit (its start).
//   split      draws on a depth image whose content (its first draw since its last whole clear) began before the
//              candidate's latest start, recorded after that start: a change there would have split that content.
//              Content older than the candidate's start before that is no frame's (a depth the game never clears),
//              and no choice of start avoids it: not counted.
//   proven     a candidate with kCleanCycles starts in a row that nothing split.
//   frame start  a submit that is the start of a proven candidate, where that candidate holds at least half the draws
//              of the proven candidate that holds the most (the scene's depth, not a small target cleared beside it),
//              and where the submit itself draws on no content begun since the candidate's start before. Both guard
//              a proof that has gone stale: an emulator reuses its depth images in new roles, and one proven while
//              it was cleared at the frame's start is cleared in the frame's middle a scene later. The retrospective
//              judgement catches that a cycle late; these catch it at the submit.
//
// The rule (MayChange), the first that applies:
//   proven   a proven candidate started within kLivePresents presents: a change goes ahead of the next such start.
//   wait     none has, for up to kProofWait presents since the beginning, kProofWaitAgain since one last had: no
//            change, while the candidates are judged. A scene change that replaces the depth images costs presents
//            of a still convergence, not a flash.
//   scene    nothing was proven in that time (a game whose clears all split something): the caller's older rule, a
//            submit that clears the scene's depth anywhere in it, while such a submit is seen.
//   none     ahead of any submit.
//
// Sequence numbers count the events in the order the submits are seen.

#pragma once

#include <stdint.h>
#include <vector>
#include <unordered_map>

namespace wiz3d {
namespace vk {

// One doubled depth image in a command buffer, in command order: a whole clear, or a stereo pass's draws.
struct DepthEvent
{
    uint64_t image;         // the game's image (the left eye's)
    uint32_t draws;         // 0 for a clear
    bool     clear;
    uint32_t w, h;          // the image's size, for the log
};

class FrameStarts
{
public:
    static constexpr uint32_t kCleanCycles = 4;     // starts in a row with no split before a candidate is proven
    static constexpr uint32_t kLivePresents = 16;   // a proven candidate not seen for this many presents is gone
    static constexpr uint32_t kProofWait = 24;      // presents without a proven candidate before the scene rule
    static constexpr uint32_t kProofWaitAgain = 240;    // the same once one has been proven: it will be again

    enum Rule { RuleNone = 0, RuleScene = 1, RuleProven = 2, RuleWait = 3 };

    struct Track
    {
        uint64_t content = 0;       // sequence of the first draw since the last whole clear; 0: holds nothing drawn
        uint64_t mark = 0;          // as a candidate: the sequence its latest start has, 0: never one
        uint64_t prevMark = 0;      // and the start before
        uint32_t markFrame = 0;     // the present count at the latest start
        uint32_t cycles = 0;        // starts completed
        uint32_t clean = 0;         // of them, the latest ones in a row with no split
        uint32_t splits = 0;        // draws that split content since the latest start
        uint64_t splitImage = 0;    // the last image whose content a change at this candidate would have split
        uint32_t splitW = 0, splitH = 0, splitDraws = 0;
        uint32_t own = 0;           // draws on it since its latest start
        uint32_t ownLast = 0;       // in its last completed cycle
        uint32_t ownPeak = 0;       // the larger of its last two completed cycles'
        uint64_t realSplitAt = 0;   // the write whose real split of this image's content was counted
        uint32_t w = 0, h = 0;
    };

    struct Decision
    {
        bool proven = false;        // this submit is a frame start
        bool live = false;          // some proven candidate started within kLivePresents: changes wait for a frame start
    };

    // Counters since the last TakeStats.
    struct Stats
    {
        uint32_t writes = 0;        // changes of the values that went ahead of a submit
        uint32_t realSplits = 0;    // draws tested against content drawn before such a change, content of this frame
        uint32_t oldSplits = 0;     // the same, content older than the change before (a depth never cleared)
        uint64_t splitImage = 0;    // the last image really split
        uint32_t splitW = 0, splitH = 0, splitDraws = 0;
    };

    // A submit's events, before the decision whether the values change ahead of it. frame: the present count.
    Decision Begin(const std::vector<DepthEvent>& events, uint32_t frame)
    {
        Decision dec;
        const uint64_t at = m_seq + 1;      // the sequence this submit's first event gets: its start
        // The images this submit clears whole ahead of its own draws on them.
        m_scratch.clear();
        m_drawn.clear();
        for (const DepthEvent& e : events)
        {
            if (!e.image) continue;
            if (!e.clear) { if (!Has(m_drawn, e.image)) m_drawn.push_back(e.image); continue; }
            if (!Has(m_drawn, e.image) && !Has(m_scratch, e.image)) m_scratch.push_back(e.image);
        }
        for (uint64_t image : m_scratch)
        {
            Track& t = m_tracks[image];
            if (t.mark)
            {
                // The cycle since its start before ends here.
                if (t.cycles < UINT32_MAX) ++t.cycles;
                if (t.splits) t.clean = 0;
                else if (t.clean < UINT32_MAX) ++t.clean;
                t.ownPeak = t.own > t.ownLast ? t.own : t.ownLast;
                t.ownLast = t.own;
            }
            t.splits = 0;
            t.own = 0;
            t.prevMark = t.mark;
            t.mark = at;
            t.markFrame = frame;
        }
        // The most draws a live proven candidate holds in a cycle.
        uint32_t most = 0;
        for (const auto& kv : m_tracks)
        {
            const Track& t = kv.second;
            if (t.clean < kCleanCycles || frame - t.markFrame > kLivePresents) continue;
            dec.live = true;
            if (t.ownPeak > most) most = t.ownPeak;
        }
        for (uint64_t image : m_scratch)
        {
            const Track& t = m_tracks[image];
            if (t.clean >= kCleanCycles && (uint64_t)t.ownPeak * 2 >= most && !DrawsOnContentSince(events, t.prevMark))
                dec.proven = true;
        }
        return dec;
    }

    // Whether the values may change ahead of the submit Begin was just given. sceneClear: it clears the scene's depth;
    // sceneSeen: a submit that does came recently (the caller's hold).
    bool MayChange(const Decision& dec, uint32_t frame, bool sceneClear, bool sceneSeen, Rule* rule)
    {
        if (dec.live) { m_proofFrom = frame; m_everProven = true; *rule = RuleProven; return dec.proven; }
        if (frame - m_proofFrom <= (m_everProven ? kProofWaitAgain : kProofWait)) { *rule = RuleWait; return false; }
        if (sceneClear || sceneSeen) { *rule = RuleScene; return sceneClear; }
        *rule = RuleNone;
        return true;
    }

    // The same submit's events once that is decided: wrote, the values changed ahead of it. Returns whether draws here
    // tested against this frame's content from before the last change (Stats::realSplits moved).
    bool End(const std::vector<DepthEvent>& events, bool wrote)
    {
        const uint32_t splitsBefore = m_stats.realSplits;
        if (wrote)
        {
            m_prevWrite = m_write;
            m_write = m_seq + 1;
            ++m_stats.writes;
        }
        for (const DepthEvent& e : events)
        {
            if (!e.image) continue;
            const uint64_t now = ++m_seq;
            Track& z = m_tracks[e.image];
            z.w = e.w; z.h = e.h;
            if (e.clear) { z.content = 0; continue; }
            if (!e.draws) continue;
            z.own = z.own > UINT32_MAX - e.draws ? UINT32_MAX : z.own + e.draws;
            if (!z.content) { z.content = now; continue; }
            // Draws on what the image held before them.
            for (auto& kv : m_tracks)
            {
                Track& c = kv.second;
                if (!c.mark || !(z.content < c.mark) || z.content < c.prevMark) continue;
                c.splits += e.draws;
                c.splitImage = e.image; c.splitW = e.w; c.splitH = e.h; c.splitDraws = e.draws;
            }
            if (m_write && z.content < m_write && z.realSplitAt != m_write)
            {
                z.realSplitAt = m_write;
                // Before the change before this one (or with none before: its age is not known): no frame's content.
                if (!m_prevWrite || z.content < m_prevWrite) ++m_stats.oldSplits;
                else
                {
                    ++m_stats.realSplits;
                    m_stats.splitImage = e.image; m_stats.splitW = e.w; m_stats.splitH = e.h; m_stats.splitDraws = e.draws;
                }
            }
        }
        return m_stats.realSplits != splitsBefore;
    }

    const Stats& PeekStats() const { return m_stats; }

    void Forget(uint64_t image) { m_tracks.erase(image); }

    Stats TakeStats() { const Stats s = m_stats; m_stats = Stats(); return s; }
    const std::unordered_map<uint64_t, Track>& Tracks() const { return m_tracks; }

private:
    static bool Has(const std::vector<uint64_t>& v, uint64_t x)
    {
        for (uint64_t i : v) if (i == x) return true;
        return false;
    }

    // Whether these events draw on content that began at or after `since` and that they did not clear first.
    bool DrawsOnContentSince(const std::vector<DepthEvent>& events, uint64_t since)
    {
        m_drawn.clear();    // here: the images cleared so far
        for (const DepthEvent& e : events)
        {
            if (!e.image) continue;
            if (e.clear) { if (!Has(m_drawn, e.image)) m_drawn.push_back(e.image); continue; }
            if (!e.draws || Has(m_drawn, e.image)) continue;
            const auto it = m_tracks.find(e.image);
            if (it != m_tracks.end() && it->second.content && it->second.content >= since) return true;
        }
        return false;
    }

    std::unordered_map<uint64_t, Track> m_tracks;
    std::vector<uint64_t> m_scratch, m_drawn;
    uint64_t m_seq = 0;             // the last event's sequence
    uint64_t m_write = 0;           // the start of the last submit the values changed ahead of, and the one before
    uint64_t m_prevWrite = 0;
    uint32_t m_proofFrom = 0;       // the present count a proven candidate was last live at
    bool     m_everProven = false;
    Stats    m_stats;
};

}   // namespace vk
}   // namespace wiz3d

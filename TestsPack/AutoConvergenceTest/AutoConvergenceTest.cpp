/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Offline proof of Shared/AutoConvergence.h and Shared/CrosshairPlacement.h. Synthetic depth sequences are replayed
// through the loops at several frame rates, with the readback's latency, and the results checked against the model:
// the nearest object's pop-out settles on the budget, the manual value is never exceeded, cuts toward the camera snap
// and cuts away ease, something moving close to the camera does not thrash, dropouts hold, and the wall-clock
// trajectory does not depend on the frame rate. Build and run: TestsPack\AutoConvergenceTest\run.bat

#include <stdio.h>
#include <math.h>
#include <string.h>

#include "../../Shared/AutoConvergence.h"
#include "../../Shared/CrosshairPlacement.h"

using namespace wiz3d::stereo;

static int g_failures = 0;
static int g_checks   = 0;

// Relative to `scale`, the size of the terms that were added to make the value.
static void CheckClose(const char* what, double got, double want, double scale, double tol = 2e-5)
{
    ++g_checks;
    if (fabs(got - want) <= tol * (fabs(scale) + 1e-30)) return;
    ++g_failures;
    printf("  FAIL  %s: got %.9g, want %.9g (scale %.3g)\n", what, got, want, scale);
}

static void CheckTrue(const char* what, bool ok)
{
    ++g_checks;
    if (ok) return;
    ++g_failures;
    printf("  FAIL  %s\n", what);
}

static const double kNaN = sqrt(-1.0);

// Pop-out of an object at invW, per eye in symmetric terms, as a fraction of the eye image's width.
static double PopOut(double s, double c, double invW) { return 0.5 * s * (c * invW - 1.0); }

// ---------------------------------------------------------------------------------------------------------------
// Replay. A scene gives the true nearest (or aim) invW at a time; the loop receives it `latency` frames later, as the
// readback would deliver it.

typedef float (*Scene)(double t);

static const int kMaxFrames = 240 * 40;

struct Trace
{
    int    frames;
    double t[kMaxFrames];
    float  c[kMaxFrames];
    int    snaps[kMaxFrames];
};

static Trace g_tr[4];

struct AcSetup
{
    float s, manual, budget, minC;
};

static AcSetup Setup(float s, float manual, float budget = kAutoConvBudgetDefault, float minC = 0.f)
{
    AcSetup p = { s, manual, budget, minC };
    return p;
}

// Runs from t0 for `seconds`; every `every`-th frame carries a sample, the rest kNoDepthSample (a readback that
// arrives less often than frames).
static void RunAc(Scene scene, double fps, int latency, double seconds, const AcSetup& p, AutoConvergenceState& st,
                  Trace& tr, double t0 = 0.0, int every = 1)
{
    static float line[256];
    const int n = (int)(seconds * fps + 0.5);
    tr.frames = 0;
    for (int i = 0; i < n && i < kMaxFrames; ++i)
    {
        const double t = t0 + i / fps;
        line[i % 256] = scene(t);
        float delivered = i >= latency ? line[(i - latency) % 256] : kNoDepthSample;
        if (i % every != 0) delivered = kNoDepthSample;
        const float c = UpdateAutoConvergence(st, true, p.s, p.manual, p.budget, p.minC, delivered, (float)(1.0 / fps));
        tr.t[i] = t; tr.c[i] = c; tr.snaps[i] = st.snapCount;
        ++tr.frames;
    }
}

// The value at the last frame at or before t.
static float At(const Trace& tr, double t)
{
    float v = tr.c[0];
    for (int i = 0; i < tr.frames && tr.t[i] <= t + 1e-9; ++i) v = tr.c[i];
    return v;
}

static int SnapsAt(const Trace& tr, double t)
{
    int v = 0;
    for (int i = 0; i < tr.frames && tr.t[i] <= t + 1e-9; ++i) v = tr.snaps[i];
    return v;
}

// Scene parameters.
static float  g_a, g_b;
static double g_t0, g_t1, g_period, g_fps;

static float Steady(double)   { return g_a; }
static float Cut(double t)    { return t < g_t0 ? g_a : g_b; }
// Distance moving linearly from 1/g_a to 1/g_b between g_t0 and g_t1.
static float Ramp(double t)
{
    const double za = 1.0 / g_a, zb = 1.0 / g_b;
    const double f = t <= g_t0 ? 0.0 : (t >= g_t1 ? 1.0 : (t - g_t0) / (g_t1 - g_t0));
    return (float)(1.0 / (za + (zb - za) * f));
}
// g_a until g_t0, then g_b for the first half of every period and g_a for the second.
static float Square(double t)
{
    if (t < g_t0) return g_a;
    return fmod(t - g_t0, g_period) < 0.5 * g_period ? g_b : g_a;
}
// g_a, with one frame at g_b every g_period.
static float Spikes(double t)
{
    const double ph = fmod(t, g_period);
    return ph > 0.25 && ph < 0.25 + 0.999 / g_fps ? g_b : g_a;
}
// g_a until g_t0, nothing until g_t1, then g_b.
static float Dropout(double t) { return t < g_t0 ? g_a : (t < g_t1 ? kNoDepthSample : g_b); }

// ---------------------------------------------------------------------------------------------------------------
// Auto-convergence.

static void TestAcDisabled()
{
    printf("auto-convergence: disabled\n");
    AutoConvergenceState st;
    CheckTrue("off returns manual", UpdateAutoConvergence(st, false, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 20.f);
    CheckTrue("zero separation", UpdateAutoConvergence(st, true, 0.f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 20.f);
    CheckTrue("negative separation", UpdateAutoConvergence(st, true, -0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 20.f);
    CheckTrue("negative convergence", UpdateAutoConvergence(st, true, 0.05f, -20.f, 0.025f, 0.f, 0.5f, 1.f / 60) ==
                                      -20.f);
    CheckTrue("zero convergence", UpdateAutoConvergence(st, true, 0.05f, 0.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 0.f);
    CheckTrue("NaN separation", UpdateAutoConvergence(st, true, (float)kNaN, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60) ==
                                20.f);
    CheckTrue("disabled leaves no state", !st.haveNear && !st.haveConvergence && st.historyCount == 0);

    // Snap back: settle on a near object, switch off.
    g_a = 0.5f;
    RunAc(Steady, 60.0, 2, 3.0, Setup(0.05f, 20.f), st, g_tr[0]);
    CheckClose("settled", g_tr[0].c[g_tr[0].frames - 1], 4.0, 4.0, 1e-3);
    CheckTrue("switching off snaps straight back",
              UpdateAutoConvergence(st, false, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 20.f);
    CheckTrue("and resets", !st.haveNear && !st.haveConvergence && st.historyCount == 0 && st.snapCount == 0 &&
                            st.cutRunCount == 0 && st.pendingDt == 0.f);
    const float first = UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
    CheckTrue("switching on again eases in from manual", first > 6.f && first < 20.f);
    g_a = 0.5f;
    RunAc(Steady, 60.0, 2, 3.0, Setup(0.05f, 20.f), st, g_tr[0]);
    float disabledSep = UpdateAutoConvergence(st, true, 0.f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
    CheckTrue("separation going to zero snaps back too", disabledSep == 20.f && !st.haveNear);
    UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
    CheckTrue("manual going negative snaps back too",
              UpdateAutoConvergence(st, true, 0.05f, -20.f, 0.025f, 0.f, 0.5f, 1.f / 60) == -20.f && !st.haveNear);
}

// At steady state the nearest object's pop-out is the budget whenever the manual convergence would exceed it, and
// otherwise the manual value is untouched.
static void TestAcSteadyState()
{
    printf("auto-convergence: steady state\n");
    const float seps[] = { 0.02f, 0.05f, 0.1f };
    const float budgets[] = { 0.005f, 0.025f, 0.06f };
    const float manuals[] = { 5.f, 20.f, 300.f };
    const float nears[] = { 0.001f, 0.01f, 0.1f, 0.5f, 2.f };
    int pulled = 0, untouched = 0;
    for (float s : seps) for (float b : budgets) for (float m : manuals) for (float invW : nears)
    {
        AutoConvergenceState st;
        g_a = invW;
        RunAc(Steady, 60.0, 2, 8.0, Setup(s, m, b), st, g_tr[0]);
        const float c = g_tr[0].c[g_tr[0].frames - 1];
        CheckTrue("never above manual", c <= m);
        if (PopOut(s, m, invW) > b)
        {
            ++pulled;
            CheckClose("pop-out is the budget", PopOut(s, c, invW), b, 0.5 * s + b, 1e-4);
            CheckClose("target is c = (1 + 2b/s) / invW", st.target, (1.0 + 2.0 * b / s) / invW, st.target, 1e-5);
        }
        else
        {
            ++untouched;
            CheckTrue("within budget at manual: manual", c == m);
        }
    }
    CheckTrue("both branches exercised", pulled > 20 && untouched > 20);
}

static void TestAcApproachRecession()
{
    printf("auto-convergence: approach and recession\n");
    const float s = 0.05f, m = 20.f;
    AutoConvergenceState st;
    // Approach: 50 units to 2 over 4 s, then hold.
    g_a = 1.f / 50.f; g_b = 0.5f; g_t0 = 1.0; g_t1 = 5.0;
    RunAc(Ramp, 60.0, 2, 8.0, Setup(s, m), st, g_tr[0]);
    const Trace& a = g_tr[0];
    bool mono = true, ceiling = true;
    for (int i = 1; i < a.frames; ++i)
    {
        if (a.c[i] > a.c[i - 1] * (1.f + 1e-6f)) mono = false;
        if (a.c[i] > m) ceiling = false;
    }
    CheckTrue("approach: no snap", st.snapCount == 0);
    CheckTrue("approach: convergence only comes in", mono);
    CheckTrue("approach: never above manual", ceiling);
    CheckTrue("approach: untouched while far", At(a, 2.0) == m);
    CheckClose("approach: settles at the budget", PopOut(s, a.c[a.frames - 1], 0.5), 0.025, 0.05, 5e-3);
    CheckTrue("approach: it was pulling in before the object arrived", At(a, 4.9) < 14.f);

    // Recession: from that state, 2 units back to 50 over 4 s.
    g_a = 0.5f; g_b = 1.f / 50.f; g_t0 = 8.0; g_t1 = 12.0;
    RunAc(Ramp, 60.0, 2, 10.0, Setup(s, m), st, g_tr[1], 8.0);
    const Trace& r = g_tr[1];
    mono = true;
    for (int i = 1; i < r.frames; ++i)
        if (r.c[i] < r.c[i - 1] * (1.f - 1e-6f)) mono = false;
    CheckTrue("recession: no snap", st.snapCount == 0);
    CheckTrue("recession: convergence only goes out", mono);
    CheckClose("recession: back at manual", r.c[r.frames - 1], m, m, 1e-4);
    // At 8.5 s the object is at 8 units, where the instant answer would be 16.
    CheckTrue("recession: easing, well behind the instant answer", At(r, 8.5) < 8.f);
}

// A cut to a close-up snaps within the persistence window at every frame rate; the frame before the snap is still
// where it was. The snap lands on the cut's own samples, and stays.
static void TestAcCutToCloseUp()
{
    printf("auto-convergence: cut to a close-up\n");
    const double rates[] = { 30.0, 60.0, 144.0, 240.0 };
    for (double fps : rates)
    {
        const int latency = (int)(0.033 * fps + 0.5);
        AutoConvergenceState st;
        g_a = 1.f / 50.f; g_b = 0.5f; g_t0 = 2.0;
        RunAc(Cut, fps, latency, 5.0, Setup(0.05f, 20.f), st, g_tr[0]);
        const Trace& tr = g_tr[0];
        int first = -1;
        for (int i = 0; i < tr.frames; ++i) if (tr.t[i] >= g_t0) { first = i + latency; break; }
        int snap = -1;
        for (int i = 0; i < tr.frames; ++i) if (tr.c[i] < 4.04f) { snap = i; break; }
        CheckTrue("snapped once", st.snapCount == 1);
        CheckTrue("snapped", snap > 0);
        if (snap <= 0 || first < 0) continue;
        const double wait = tr.t[snap] - tr.t[first];
        CheckTrue("within the persistence window", wait <= kAutoConvCutSeconds + 1.0 / fps + 1e-6);
        CheckTrue("and not on the first sample", snap > first);
        CheckTrue("a step, not an ease: still at manual the frame before", tr.c[snap - 1] > 19.f);
        float lo = 1e9f, hi = 0.f;
        for (int i = snap; i < tr.frames; ++i) { lo = StereoMinF(lo, tr.c[i]); hi = StereoMaxF(hi, tr.c[i]); }
        CheckTrue("and it stays there", lo > 3.98f && hi < 4.02f);
    }

    // The snap goes to the median of the cut's latest samples, the farther of two.
    {
        AutoConvergenceState st;
        for (int i = 0; i < 60; ++i) UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.02f, 1.f / 60);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
        CheckTrue("one sample is not a cut", st.snapCount == 0);
        const float c = UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.8f, 1.f / 60);
        CheckTrue("two at 60 Hz are", st.snapCount == 1);
        CheckClose("snapped to the farther of two", st.nearInvW, 0.5, 0.5, 1e-6);
        CheckClose("and the convergence went with it", c, 4.0, 4.0, 1e-5);
    }
    {
        AutoConvergenceState st;
        for (int i = 0; i < 240; ++i) UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.02f, 1.f / 240);
        const float run[] = { 0.5f, 0.8f, 0.6f, 0.7f, 0.9f };
        for (int i = 0; i < 4; ++i) UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, run[i], 1.f / 240);
        CheckTrue("at 240 Hz four samples are not yet a cut", st.snapCount == 0);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, run[4], 1.f / 240);
        CheckTrue("five are", st.snapCount == 1);
        CheckClose("snapped to the median of the last three", st.nearInvW, 0.7, 0.7, 1e-6);
    }
    {
        // A sample that falls back under the ratio restarts the count.
        AutoConvergenceState st;
        for (int i = 0; i < 60; ++i) UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.02f, 1.f / 60);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.02f, 1.f / 60);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
        CheckTrue("an interrupted run is not a cut", st.snapCount == 0);
        // Just under the ratio is never a cut.
        for (int i = 0; i < 10; ++i)
            UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, st.nearInvW * 2.45f, 1.f / 60);
        CheckTrue("under the ratio is not a cut", st.snapCount == 0);
    }
    {
        // From "nothing near" (0) anything is a cut.
        AutoConvergenceState st;
        for (int i = 0; i < 60; ++i) UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.f, 1.f / 60);
        CheckTrue("nothing near is manual", UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.f, 1.f / 60) ==
                                            20.f);
        UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
        const float c = UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
        CheckTrue("a cut from nothing near snaps", st.snapCount == 1 && fabsf(c - 4.f) < 1e-3f);
    }
}

// A cut away eases out.
static void TestAcCutAway()
{
    printf("auto-convergence: cut away\n");
    AutoConvergenceState st;
    g_a = 0.5f; g_b = 1.f / 50.f; g_t0 = 3.0;
    RunAc(Cut, 60.0, 2, 10.0, Setup(0.05f, 20.f), st, g_tr[0]);
    const Trace& tr = g_tr[0];
    CheckTrue("no snap", st.snapCount == 0);
    CheckClose("settled before the cut", At(tr, 2.99), 4.0, 4.0, 1e-3);
    const double arrive = g_t0 + 2.0 / 60.0;
    CheckTrue("a frame after, hardly moved", At(tr, arrive + 1.0 / 60.0) < 4.2f);
    const float q = At(tr, arrive + 0.25);
    CheckTrue("a quarter second after, still easing", q > 4.2f && q < 12.f);
    CheckClose("back at manual", At(tr, 9.99), 20.0, 20.0, 1e-4);
}

// Something close to the camera moving in and out does not thrash; single-frame spikes do nothing.
static void TestAcOscillation()
{
    printf("auto-convergence: oscillation near the camera\n");
    const double rates[] = { 60.0, 240.0 };
    for (double fps : rates)
    {
        const int latency = (int)(0.033 * fps + 0.5);
        AutoConvergenceState st;
        g_a = 0.1f; g_b = 0.3f; g_t0 = 2.0; g_period = 1.0;
        RunAc(Square, fps, latency, 14.0, Setup(0.05f, 20.f), st, g_tr[0]);
        CheckTrue("3x in and out once a second: at most the first approach snaps", st.snapCount <= 1);
        AutoConvergenceState st2;
        g_a = 0.1f; g_b = 0.5f; g_t0 = 2.0; g_period = 0.4;
        RunAc(Square, fps, latency, 14.0, Setup(0.05f, 20.f), st2, g_tr[1]);
        CheckTrue("5x in and out 2.5 times a second: at most the first approach snaps", st2.snapCount <= 1);
        float lo = 1e9f;
        for (int i = g_tr[1].frames / 2; i < g_tr[1].frames; ++i) lo = StereoMinF(lo, g_tr[1].c[i]);
        CheckTrue("and it holds near the protective value", lo > 3.2f);
    }
    AutoConvergenceState st;
    g_a = 0.2f; g_b = 1.f; g_period = 0.5; g_fps = 60.0;
    RunAc(Spikes, 60.0, 2, 10.0, Setup(0.05f, 20.f), st, g_tr[0]);
    float lo = 1e9f, hi = 0.f;
    for (int i = g_tr[0].frames / 4; i < g_tr[0].frames; ++i)
    {
        lo = StereoMinF(lo, g_tr[0].c[i]);
        hi = StereoMaxF(hi, g_tr[0].c[i]);
    }
    CheckTrue("single-frame spikes: no snap", st.snapCount == 0);
    CheckTrue("single-frame spikes: the convergence does not move", lo > 9.95f && hi < 10.05f);
}

static void TestAcDropouts()
{
    printf("auto-convergence: dropouts\n");
    AutoConvergenceState st;
    g_a = 0.5f; g_b = 1.f / 50.f; g_t0 = 3.0; g_t1 = 5.0;
    RunAc(Dropout, 60.0, 2, 10.0, Setup(0.05f, 20.f), st, g_tr[0]);
    const Trace& tr = g_tr[0];
    float lo = 1e9f, hi = 0.f;
    for (int i = 0; i < tr.frames; ++i)
        if (tr.t[i] > 3.1 && tr.t[i] < 5.0) { lo = StereoMinF(lo, tr.c[i]); hi = StereoMaxF(hi, tr.c[i]); }
    CheckTrue("held through the dropout", lo > 3.996f && hi < 4.004f);
    CheckTrue("then eases out", At(tr, 5.1) < 4.5f && At(tr, 9.99) > 19.9f);

    AutoConvergenceState none;
    g_a = kNoDepthSample;
    RunAc(Steady, 60.0, 2, 2.0, Setup(0.05f, 20.f), none, g_tr[1]);
    CheckTrue("no sample ever: manual", g_tr[1].c[g_tr[1].frames - 1] == 20.f && !none.haveNear);

    // A pull-in in flight keeps going to the held target through a dropout, and stops there.
    AutoConvergenceState flight;
    for (int i = 0; i < 3; ++i) UpdateAutoConvergence(flight, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
    float prev = 20.f;
    bool mono = true;
    float c = 0.f;
    for (int i = 0; i < 300; ++i)
    {
        c = UpdateAutoConvergence(flight, true, 0.05f, 20.f, 0.025f, 0.f, i % 2 ? kNoDepthSample : (float)kNaN,
                                  1.f / 60);
        if (c > prev * (1.f + 1e-6f) || c < 4.f * (1.f - 1e-5f)) mono = false;
        prev = c;
    }
    CheckTrue("a dropout mid-pull continues to the held target", mono && fabsf(c - 4.f) < 1e-3f);
    UpdateAutoConvergence(flight, true, 0.05f, 20.f, 0.025f, 0.f, -0.5f, 1.f / 60);
    CheckTrue("a negative sample is no sample", flight.nearInvW == 0.5f);

    // After a long dropout every older sample has aged out of the median's window; a spike as the first sample back
    // must still be outvoted.
    AutoConvergenceState back;
    for (int i = 0; i < 180; ++i) UpdateAutoConvergence(back, true, 0.05f, 20.f, 0.025f, 0.f, 0.2f, 1.f / 60);
    for (int i = 0; i < 120; ++i) UpdateAutoConvergence(back, true, 0.05f, 20.f, 0.025f, 0.f, kNoDepthSample, 1.f / 60);
    bool steady = true;
    for (int i = 0; i < 60; ++i)
    {
        const float cb = UpdateAutoConvergence(back, true, 0.05f, 20.f, 0.025f, 0.f, i == 0 ? 1.f : 0.2f, 1.f / 60);
        if (fabsf(cb - 10.f) > 0.1f || fabsf(back.nearInvW - 0.2f) > 0.002f) steady = false;
    }
    CheckTrue("a spike as the first sample after a dropout does nothing", steady && back.snapCount == 0);

    // A readback every fourth frame follows the same trajectory as one every frame.
    AutoConvergenceState every1, every4;
    g_a = 1.f / 50.f; g_b = 0.5f; g_t0 = 1.0; g_t1 = 4.0;
    RunAc(Ramp, 240.0, 8, 6.0, Setup(0.05f, 20.f), every1, g_tr[2]);
    RunAc(Ramp, 240.0, 8, 6.0, Setup(0.05f, 20.f), every4, g_tr[3], 0.0, 4);
    double worst = 0.0;
    for (int i = 0; i < g_tr[2].frames; ++i)
        worst = fmax(worst, fabs(g_tr[2].c[i] - g_tr[3].c[i]) / g_tr[2].c[i]);
    CheckTrue("sparse readback: the same trajectory within 3%", worst < 0.03);
}

// Through the grid statistic: look at a near wall (pulled in), then up at open sky (NearestInvW 0, nothing near): it
// relaxes to manual instead of holding the wall's convergence. A frame whose region has no finite cell holds.
static float g_wallGrid[kDepthGridMaxCells];

static float GridNearest(float cell)
{
    for (int i = 0; i < kDepthGridMaxCells; ++i) g_wallGrid[i] = cell;
    const DepthGrid g = MakeDepthGrid(g_wallGrid, kDepthGridWidth, kDepthGridHeight, kDepthGridWidth, 0.f);
    return NearestInvW(g, FullFrame());
}

static void TestAcWallThenSky()
{
    printf("auto-convergence: a wall, then the sky\n");
    const float s = 0.05f, m = 20.f;
    const float wall = GridNearest(0.5f), sky = GridNearest(0.f), none = GridNearest((float)kNaN);
    CheckTrue("the grid reads the wall, the sky as nothing near, NaN as no sample",
              wall == 0.5f && sky == 0.f && none == kNoDepthSample);
    AutoConvergenceState st;
    float c = m;
    for (int i = 0; i < 180; ++i) c = UpdateAutoConvergence(st, true, s, m, 0.025f, 0.f, wall, 1.f / 60);
    CheckClose("pulled in for the wall", c, 4.0, 4.0, 1e-3);
    float prev = c;
    bool mono = true;
    for (int i = 0; i < 600; ++i)
    {
        c = UpdateAutoConvergence(st, true, s, m, 0.025f, 0.f, sky, 1.f / 60);
        if (c < prev * (1.f - 1e-6f)) mono = false;
        prev = c;
        if (i == 14) CheckTrue("a quarter second into the sky, easing out", c > 4.2f && c < 12.f);
    }
    CheckTrue("into the sky: only goes out, no snap", mono && st.snapCount == 0);
    CheckClose("ten seconds of sky: back at manual", c, m, m, 1e-4);
    // The same sequence with frames that carry no finite cell holds the wall instead.
    AutoConvergenceState held;
    for (int i = 0; i < 180; ++i) UpdateAutoConvergence(held, true, s, m, 0.025f, 0.f, wall, 1.f / 60);
    for (int i = 0; i < 600; ++i) c = UpdateAutoConvergence(held, true, s, m, 0.025f, 0.f, none, 1.f / 60);
    CheckClose("no finite cell: the wall is held", c, 4.0, 4.0, 1e-3);
    // And back from the sky to the wall is an approach: it snaps.
    for (int i = 0; i < 3; ++i) c = UpdateAutoConvergence(st, true, s, m, 0.025f, 0.f, wall, 1.f / 60);
    CheckTrue("from the sky back to the wall: a cut", st.snapCount == 1 && fabsf(c - 4.f) < 1e-3f);
}

// The near-plane floor: twice the near plane, in the convergence's unit, from the map the grid was reduced with.
static void TestNearPlaneFloor()
{
    printf("near-plane floor\n");
    CheckTrue("the constant", kConvergenceNearPlaneFloor == 2.f);
    CheckClose("twice the near plane", ConvergenceFloorFromNearPlane(1.f / 0.1f), 0.2, 0.2, 1e-6);
    volatile float big = 3e38f;
    const float unknowns[] = { 0.f, -3.f, (float)kNaN, big * 10.f };
    for (float u : unknowns) CheckTrue("an unknown near plane is no floor", ConvergenceFloorFromNearPlane(u) == 0.f);
    volatile float tiny = 1e-45f;
    CheckTrue("a floor too far to represent is none", ConvergenceFloorFromNearPlane(tiny) == 0.f);

    // Projections as stereo::SceneZRow reports them, depth = m22 + m23 / w, through viewport depth ranges.
    struct Case { const char* name; double m22, m23, zn; };
    const double n = 0.5, f = 2000.0;
    const Case cases[] = { { "standard", f / (f - n), -n * f / (f - n), n }, { "reversed", -n / (f - n), n * f / (f - n), n },
                           { "infinite", 1.0, -n, n }, { "reversed infinite", 0.0, n, n } };
    const float ranges[][2] = { { 0.f, 1.f }, { 0.25f, 0.75f }, { 1.f, 0.f } };
    for (const Case& k : cases) for (const float* r : ranges)
    {
        DepthMap ofDepth, map;
        CheckTrue("z row builds", DepthMapFromZRow((float)k.m22, (float)k.m23, ofDepth));
        CheckTrue("range composes", DepthMapWithDepthRange(ofDepth, r[0], r[1], map));
        CheckClose(k.name, ConvergenceFloorFromNearPlane(NearPlaneInvW(map, r[0], r[1])), 2.0 * k.zn, 2.0 * k.zn, 1e-5);
    }
    // DX9's shader-only map counts the near plane as 1: the floor is 2.
    const float Q = (float)(1e7 / (1e7 - 1.0));
    for (const float* r : ranges)
    {
        DepthMap map;
        CheckTrue("range composes", DepthMapWithDepthRange(Dx9ShaderOnlyDepthMap(Q), r[0], r[1], map));
        CheckClose("DX9 shader-only: 2", ConvergenceFloorFromNearPlane(NearPlaneInvW(map, r[0], r[1])), 2.0, 2.0, 1e-6);
    }

    // In the loop: an object whose budget convergence (0.3) is nearer than the floor (twice a 0.5 near plane) stops
    // at the floor.
    AutoConvergenceState st;
    g_a = 5.f;   // 0.2 units
    RunAc(Steady, 60.0, 2, 6.0, Setup(0.05f, 20.f, kAutoConvBudgetDefault, ConvergenceFloorFromNearPlane(2.f)), st, g_tr[0]);
    CheckClose("auto-convergence stops at the floor", g_tr[0].c[g_tr[0].frames - 1], 1.0, 1.0, 1e-4);
}

static void TestAcBudgetFloorManual()
{
    printf("auto-convergence: budget, floor and manual changes\n");
    struct Case { float budget, minC, want; };
    const Case cases[] = { { 0.025f, 0.f, 4.f }, { 0.05f, 0.f, 6.f }, { 0.f, 0.f, 2.f }, { -0.01f, 0.f, 2.f },
                           { 0.025f, 5.f, 5.f }, { 0.025f, 30.f, 20.f }, { 0.025f, 3.f, 4.f } };
    for (const Case& k : cases)
    {
        AutoConvergenceState st;
        g_a = 0.5f;
        RunAc(Steady, 60.0, 2, 6.0, Setup(0.05f, 20.f, k.budget, k.minC), st, g_tr[0]);
        CheckClose("budget and floor", g_tr[0].c[g_tr[0].frames - 1], k.want, k.want, 1e-4);
        CheckTrue("the reported target is never above manual either", st.target <= 20.f);
    }
    AutoConvergenceState st;
    g_a = 0.5f;
    RunAc(Steady, 60.0, 2, 4.0, Setup(0.05f, 20.f), st, g_tr[0]);
    CheckTrue("manual moved under the current value: manual at once",
              UpdateAutoConvergence(st, true, 0.05f, 3.f, 0.025f, 0.f, 0.5f, 1.f / 60) == 3.f);
    const float back = UpdateAutoConvergence(st, true, 0.05f, 20.f, 0.025f, 0.f, 0.5f, 1.f / 60);
    CheckTrue("manual moved back: eases from where it was", back > 3.f && back < 3.2f);
    RunAc(Steady, 60.0, 2, 4.0, Setup(0.05f, 20.f, 0.05f), st, g_tr[0]);
    CheckClose("a larger budget lets it out", g_tr[0].c[g_tr[0].frames - 1], 6.0, 6.0, 1e-4);
    CheckTrue("and it eased there", g_tr[0].c[0] < 4.5f);
}

// Random scenes, readback gaps, manual and budget changes: never above the manual value, always finite and positive.
static void TestAcCeilingFuzz()
{
    printf("auto-convergence: ceiling under random input\n");
    unsigned rng = 777u;
    AutoConvergenceState st;
    float invW = 0.1f, manual = 20.f, budget = 0.025f, minC = 0.f, s = 0.05f;
    bool ok = true;
    int bad = 0;
    for (int i = 0; i < 200000; ++i)
    {
        rng = rng * 1664525u + 1013904223u;
        const unsigned r = rng >> 8;
        if (r % 97 == 0) invW = (float)(r % 1000) * 0.002f;                     // a jump, sometimes to 0
        else invW = StereoMaxF(0.f, invW * (1.f + ((float)(r % 201) - 100.f) * 0.0005f));
        if (r % 1009 == 0) manual = 0.5f + (float)(r % 500);
        if (r % 1013 == 0) budget = (float)(r % 100) * 0.001f;
        if (r % 1019 == 0) minC = (float)(r % 50);
        if (r % 2003 == 0) s = 0.005f + (float)(r % 30) * 0.005f;
        const float sample = r % 10 == 0 ? kNoDepthSample : invW;
        const float dt = r % 7 == 0 ? 1.f / 30.f : (r % 5 == 0 ? 1.f / 300.f : 1.f / 90.f);
        const float c = UpdateAutoConvergence(st, true, s, manual, budget, minC, sample, dt);
        if (!(c <= manual) || !(c > 0.f) || !StereoIsFinite(c)) { ok = false; ++bad; }
    }
    CheckTrue("never above manual, always finite and positive", ok);
    if (!ok) printf("    %d bad frames\n", bad);
}

// The same input in wall-clock time gives the same convergence at 30, 60 and 240 fps.
static float Script(double t)
{
    double z;
    if (t < 1.0) z = 50.0;
    else if (t < 3.0) z = 50.0 + (5.0 - 50.0) * (t - 1.0) / 2.0;
    else if (t < 5.0) z = 5.0;
    else if (t < 8.0) z = 40.0;
    else if (t < 10.0) z = 1.5;
    else if (t < 12.0) z = 1.5 + (10.0 - 1.5) * (t - 10.0) / 2.0;
    else z = 10.0;
    return (float)(1.0 / z);
}

static void TestAcFrameRate()
{
    printf("auto-convergence: frame-rate independence\n");
    const double rates[] = { 30.0, 60.0, 240.0 };
    for (int k = 0; k < 3; ++k)
    {
        AutoConvergenceState st;
        RunAc(Script, rates[k], (int)(0.033 * rates[k] + 0.5), 16.0, Setup(0.05f, 20.f), st, g_tr[k]);
        CheckTrue("one snap, the cut at 8 s", st.snapCount == 1 && SnapsAt(g_tr[k], 7.99) == 0);
    }
    // Two measures. Plainly, the relative difference from 60 fps. And allowing one 30 fps frame of timing (the
    // half-frame hold of each cascaded EMA differs with the frame time): the value must lie within 1% of the range
    // the 60 fps trace covers in that window.
    double worst = 0.0, worstTimed = 0.0;
    const double slack = 1.0 / 30.0;
    for (int i = 1; i < 1600; ++i)
    {
        const double t = i * 0.01;
        if ((t > 4.95 && t < 5.2) || (t > 7.95 && t < 8.2)) continue;   // a frame's timing at the cuts
        const double ref = At(g_tr[1], t);
        double lo = ref, hi = ref;
        for (int j = 0; j < g_tr[1].frames; ++j)
            if (g_tr[1].t[j] >= t - slack && g_tr[1].t[j] <= t + slack)
            {
                lo = fmin(lo, g_tr[1].c[j]);
                hi = fmax(hi, g_tr[1].c[j]);
            }
        for (int k = 0; k < 3; k += 2)
        {
            const double v = At(g_tr[k], t);
            worst = fmax(worst, fabs(v - ref) / ref);
            const double out = v < lo ? (lo - v) / lo : (v > hi ? (v - hi) / hi : 0.0);
            worstTimed = fmax(worstTimed, out);
        }
    }
    printf("    worst difference from 60 fps: %.2f%%, %.2f%% allowing a 30 fps frame of timing\n", worst * 100.0,
           worstTimed * 100.0);
    CheckTrue("30 and 240 fps within 5% of 60 fps", worst < 0.05);
    CheckTrue("and within 1% allowing a 30 fps frame of timing", worstTimed < 0.01);
}

// ---------------------------------------------------------------------------------------------------------------
// Autofocus.

struct AfRun
{
    float manual, followSpeed, minC;
};

static void RunAf(Scene scene, double fps, double seconds, const AfRun& p, AutofocusState& st, Trace& tr,
                  double t0 = 0.0)
{
    const int n = (int)(seconds * fps + 0.5);
    tr.frames = 0;
    for (int i = 0; i < n && i < kMaxFrames; ++i)
    {
        const double t = t0 + i / fps;
        const float c = UpdateAutofocus(st, true, 0.05f, p.manual, false, scene(t), p.followSpeed, p.minC,
                                        (float)(1.0 / fps));
        tr.t[i] = t; tr.c[i] = c; tr.snaps[i] = 0;
        ++tr.frames;
    }
}

static void TestAutofocus()
{
    printf("autofocus\n");
    AutofocusState st;
    CheckTrue("off returns manual", UpdateAutofocus(st, false, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60) == 20.f);
    CheckTrue("zero separation", UpdateAutofocus(st, true, 0.f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60) == 20.f);
    CheckTrue("negative convergence", UpdateAutofocus(st, true, 0.05f, -20.f, false, 0.1f, 1.f, 0.f, 1.f / 60) == -20.f);
    CheckTrue("disabled leaves no ratio", !st.haveRatio);

    // Switched on with the centre at 10 units: the ratio is 20 * 0.1 = 2, and the first frame is manual.
    const AfRun p = { 20.f, 1.f, 0.f };
    CheckTrue("the first frame is manual", UpdateAutofocus(st, true, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60) ==
                                           20.f);
    CheckClose("ratio recorded", st.ratio, 2.0, 2.0, 1e-6);
    g_a = 0.1f; g_b = 0.2f; g_t0 = 0.0; g_t1 = 2.0;   // approaching, 10 to 5 units
    RunAf(Ramp, 60.0, 6.0, p, st, g_tr[0]);
    CheckClose("approached: c * invW is held", g_tr[0].c[g_tr[0].frames - 1] * 0.2, 2.0, 2.0, 6e-3);
    g_a = 0.2f; g_b = 0.025f; g_t0 = 6.0; g_t1 = 9.0;  // receding to 40 units
    RunAf(Ramp, 60.0, 8.0, p, st, g_tr[0], 6.0);
    const float far = g_tr[0].c[g_tr[0].frames - 1];
    CheckClose("receded: c * invW is held", far * 0.025, 2.0, 2.0, 6e-3);
    CheckTrue("receded: the manual value is not a ceiling", far > 70.f);

    // A cut eases at the follow speed: 90% of the 1/c gap in 2 / (1 + speed) seconds, at any frame rate.
    const double rates[] = { 30.0, 60.0, 240.0 };
    const float speeds[] = { 1.f, 3.f, 0.f };
    for (float sp : speeds) for (double fps : rates)
    {
        AutofocusState a;
        UpdateAutofocus(a, true, 0.05f, 20.f, false, 0.1f, sp, 0.f, (float)(1.0 / fps));
        g_a = 0.5f;
        const AfRun q = { 20.f, sp, 0.f };
        const double t90 = 2.0 / (1.0 + sp);
        RunAf(Steady, fps, t90 * 3.0, q, a, g_tr[1]);
        CheckTrue("a cut eases", g_tr[1].c[0] > 8.f);
        const double inv = 1.0 / At(g_tr[1], t90 - 0.5 / fps);
        CheckClose("90% of the gap in the follow time", (inv - 0.05) / (0.25 - 0.05), 0.9, 1.0, 0.012);
        CheckClose("then there", g_tr[1].c[g_tr[1].frames - 1], 4.0, 4.0, 6e-3);
    }

    // An empty centre holds.
    AutofocusState h;
    UpdateAutofocus(h, true, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60);
    g_a = 0.2f;
    RunAf(Steady, 60.0, 4.0, p, h, g_tr[2]);
    const float held = g_tr[2].c[g_tr[2].frames - 1];
    CheckClose("settled", held, 10.0, 10.0, 6e-3);
    const float empties[] = { kNoDepthSample, 0.f, (float)kNaN, -0.3f };
    for (float e : empties)
        for (int i = 0; i < 60; ++i)
            CheckTrue("an empty centre holds", UpdateAutofocus(h, true, 0.05f, 20.f, false, e, 1.f, 0.f, 1.f / 60) ==
                                               held);
    // A dropout mid-ease continues to the held target.
    AutofocusState mid;
    UpdateAutofocus(mid, true, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60);
    UpdateAutofocus(mid, true, 0.05f, 20.f, false, 0.5f, 1.f, 0.f, 1.f / 60);
    float c = 0.f;
    for (int i = 0; i < 300; ++i) c = UpdateAutofocus(mid, true, 0.05f, 20.f, false, kNoDepthSample, 1.f, 0.f, 1.f / 60);
    CheckClose("a dropout mid-ease reaches the held target", c, 4.0, 4.0, 6e-3);

    // Changing the manual value records the ratio again.
    CheckTrue("manual changed: manual at once",
              UpdateAutofocus(h, true, 0.05f, 30.f, true, 0.2f, 1.f, 0.f, 1.f / 60) == 30.f);
    CheckClose("new ratio", h.ratio, 6.0, 6.0, 1e-6);
    g_a = 0.1f;
    const AfRun p30 = { 30.f, 1.f, 0.f };
    RunAf(Steady, 60.0, 5.0, p30, h, g_tr[2]);
    CheckClose("follows the new ratio", g_tr[2].c[g_tr[2].frames - 1], 60.0, 60.0, 6e-3);
    CheckTrue("a different manual value records again without the flag",
              UpdateAutofocus(h, true, 0.05f, 25.f, false, 0.1f, 1.f, 0.f, 1.f / 60) == 25.f);
    CheckClose("from it", h.ratio, 2.5, 2.5, 1e-6);
    CheckTrue("the flag alone records again",
              UpdateAutofocus(h, true, 0.05f, 25.f, true, 0.05f, 1.f, 0.f, 1.f / 60) == 25.f);
    CheckClose("from the current aim", h.ratio, 1.25, 1.25, 1e-6);
    CheckTrue("recorded with no sample: manual",
              UpdateAutofocus(h, true, 0.05f, 40.f, true, kNoDepthSample, 1.f, 0.f, 1.f / 60) == 40.f && !h.haveRatio);
    CheckTrue("still manual", UpdateAutofocus(h, true, 0.05f, 40.f, false, kNoDepthSample, 1.f, 0.f, 1.f / 60) == 40.f);
    CheckTrue("recorded on the first sample",
              UpdateAutofocus(h, true, 0.05f, 40.f, false, 0.25f, 1.f, 0.f, 1.f / 60) == 40.f && h.haveRatio);
    CheckClose("from it", h.ratio, 10.0, 10.0, 1e-6);

    // Off, or a separation or manual value that is not positive, while it is following: manual at once, and reset.
    const float offSeps[] = { 0.f, -0.05f, (float)kNaN };
    for (float sep : offSeps)
    {
        AutofocusState o;
        UpdateAutofocus(o, true, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60);
        for (int i = 0; i < 120; ++i) UpdateAutofocus(o, true, 0.05f, 20.f, false, 0.2f, 1.f, 0.f, 1.f / 60);
        CheckTrue("a separation that is not positive: manual, reset",
                  UpdateAutofocus(o, true, sep, 20.f, false, 0.2f, 1.f, 0.f, 1.f / 60) == 20.f && !o.haveRatio);
    }
    AutofocusState o;
    UpdateAutofocus(o, true, 0.05f, 20.f, false, 0.1f, 1.f, 0.f, 1.f / 60);
    for (int i = 0; i < 120; ++i) UpdateAutofocus(o, true, 0.05f, 20.f, false, 0.2f, 1.f, 0.f, 1.f / 60);
    CheckTrue("switched off while following: manual, reset",
              UpdateAutofocus(o, false, 0.05f, 20.f, false, 0.2f, 1.f, 0.f, 1.f / 60) == 20.f && !o.haveRatio &&
              !o.haveConvergence);

    // The floor.
    AutofocusState f;
    UpdateAutofocus(f, true, 0.05f, 20.f, false, 0.1f, 1.f, 5.f, 1.f / 60);
    g_a = 1.f;
    const AfRun pf = { 20.f, 1.f, 5.f };
    RunAf(Steady, 60.0, 5.0, pf, f, g_tr[2]);
    float lo = 1e9f;
    for (int i = 0; i < g_tr[2].frames; ++i) lo = StereoMinF(lo, g_tr[2].c[i]);
    CheckTrue("never under the floor", lo >= 5.f);
    CheckClose("settles on it", g_tr[2].c[g_tr[2].frames - 1], 5.0, 5.0, 6e-3);
    AutofocusState f2;
    UpdateAutofocus(f2, true, 0.05f, 3.f, false, 0.1f, 1.f, 5.f, 1.f / 60);
    const AfRun pf2 = { 3.f, 1.f, 5.f };
    RunAf(Steady, 60.0, 5.0, pf2, f2, g_tr[2]);
    CheckClose("a manual value under the floor is the floor", g_tr[2].c[g_tr[2].frames - 1], 3.0, 3.0, 6e-3);
    AutofocusState f3;
    UpdateAutofocus(f3, true, 0.05f, 3.f, false, 0.1f, 1.f, 0.f, 1.f / 60);
    const AfRun pf3 = { 3.f, 1.f, 0.f };
    RunAf(Steady, 60.0, 5.0, pf3, f3, g_tr[2]);
    CheckClose("no floor", g_tr[2].c[g_tr[2].frames - 1], 0.3, 0.3, 6e-3);
    // A floor above manual (a convergence below 5 against the legacy 1 / Max_ABS_rZPS of 5, or below twice the near
    // plane): manual is the floor, and it still moves out from it.
    AutofocusState f4;
    UpdateAutofocus(f4, true, 0.05f, 3.f, false, 0.1f, 1.f, 5.f, 1.f / 60);
    g_a = 0.025f;   // the centre recedes from 10 units to 40
    RunAf(Steady, 60.0, 6.0, pf2, f4, g_tr[2]);
    CheckClose("a floor above manual: it still follows out", g_tr[2].c[g_tr[2].frames - 1], 12.0, 12.0, 6e-3);
    g_a = 1.f;
    RunAf(Steady, 60.0, 6.0, pf2, f4, g_tr[2]);
    CheckClose("and comes back in as far as manual", g_tr[2].c[g_tr[2].frames - 1], 3.0, 3.0, 6e-3);
    const float noFloors[] = { 0.f, -5.f, (float)kNaN };
    for (float nf : noFloors)
    {
        AutofocusState f5;
        UpdateAutofocus(f5, true, 0.05f, 3.f, false, 0.1f, 1.f, nf, 1.f / 60);
        const AfRun pf5 = { 3.f, 1.f, nf };
        g_a = 1.f;
        RunAf(Steady, 60.0, 5.0, pf5, f5, g_tr[2]);
        CheckClose("0, negative or NaN: no floor", g_tr[2].c[g_tr[2].frames - 1], 0.3, 0.3, 6e-3);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Crosshair.

static void TestCrosshairOffsets()
{
    printf("crosshair offsets\n");
    const float es[] = { -0.1f, -0.05f, 0.f, 0.05f, 0.1f };
    const float convs[] = { 0.5f, 10.f, 250.f };
    const float widths[] = { 960.f, 1920.f };
    for (float e : es) for (float c : convs) for (float W : widths)
    {
        CheckClose("zero on the screen plane", CrosshairPixelOffset(e, c, 1.f / c, W), 0.0, fabs(e) * W, 1e-6);
        const double zs[] = { 0.2, 1.0, 3.0, 1e5 };
        for (double k : zs)
        {
            const float z = (float)(k * c);
            CheckClose("the overlay pixel shift", CrosshairPixelOffset(e, c, 1.f / z, W), PixelShift(e, c, z, W),
                       fabs(e) * W * (1.0 + 1.0 / k), 1e-5);
        }
    }
    // Right minus left is the model's disparity in every eye mode, and the correlator inverts it.
    const float seps[] = { 0.02f, 0.05f, 0.12f };
    for (int mode = 0; mode < 3; ++mode) for (float s : seps) for (float c : convs)
    {
        float eL, eR;
        EyeSeparations(s, (EyeMode)mode, eL, eR);
        const double invs[] = { 0.0, 0.3 / c, 1.0 / c, 4.0 / c };
        for (double invW : invs)
        {
            const double d = (double)CrosshairPixelOffset(eR, c, (float)invW, 1920.f) -
                             CrosshairPixelOffset(eL, c, (float)invW, 1920.f);
            CheckClose("right minus left is s * W * (1 - c * invW)", d, s * 1920.0 * (1.0 - c * invW),
                       s * 1920.0 * (1.0 + c * invW), 1e-5);
            if (invW > 0.0)
                CheckClose("the correlator reads it back", InvWFromDisparity((float)d, DisparityRightMinusLeft, s, c,
                                                                             1920.f),
                           invW, (1.0 + c * invW) / c, 1e-5);
        }
        CheckTrue("a nearer object is crossed: left image right of the right image",
                  CrosshairPixelOffset(eL, c, 4.f / c, 1920.f) > CrosshairPixelOffset(eR, c, 4.f / c, 1920.f));
    }
}

static void TestAimSmoothing()
{
    printf("aim depth\n");
    AimDepthState st;
    CheckClose("the screen plane before any sample", AimDepthInvW(st, 8.f), 0.125, 0.125, 1e-7);
    CheckClose("and it follows the convergence", AimDepthInvW(st, 4.f), 0.25, 0.25, 1e-7);
    CheckTrue("no convergence, no depth", AimDepthInvW(st, 0.f) == 0.f && AimDepthInvW(st, -2.f) == 0.f);
    CheckTrue("no data keeps the screen plane", UpdateAimDepth(st, kNoDepthSample, 8.f, 1.f / 60) == 0.125f);
    CheckTrue("sky keeps the screen plane", UpdateAimDepth(st, 0.f, 8.f, 1.f / 60) == 0.125f && !st.have);
    CheckTrue("the first sample lands", UpdateAimDepth(st, 0.1f, 8.f, 1.f / 60) == 0.1f);
    CheckTrue("within the dead band nothing moves", UpdateAimDepth(st, 0.1009f, 8.f, 1.f / 60) == 0.1f &&
                                                    UpdateAimDepth(st, 0.0991f, 8.f, 1.f / 60) == 0.1f);
    CheckClose("past it, a quarter of the gap per 60 Hz frame", UpdateAimDepth(st, 0.2f, 8.f, 1.f / 60), 0.125, 0.125,
               1e-5);
    // The dead band is relative: 5% of a far depth moves it, 0.75% of a near one does not.
    AimDepthState rel;
    UpdateAimDepth(rel, 0.1f, 8.f, 1.f / 60);
    CheckTrue("5% of a far depth is past the dead band", UpdateAimDepth(rel, 0.105f, 8.f, 1.f / 60) > 0.1f);
    rel.Reset();
    UpdateAimDepth(rel, 2.f, 8.f, 1.f / 60);
    CheckTrue("0.75% of a near depth is within it", UpdateAimDepth(rel, 2.015f, 8.f, 1.f / 60) == 2.f);
    const float before = st.invW;
    const float empties[] = { kNoDepthSample, 0.f, (float)kNaN, -0.5f };
    for (float e : empties) CheckTrue("no data holds", UpdateAimDepth(st, e, 8.f, 1.f / 60) == before);
    CheckTrue("whatever the convergence", UpdateAimDepth(st, kNoDepthSample, 2.f, 1.f / 60) == before);

    // The same step at 240 fps reaches the same point after the same time, and so does a sample every fourth frame.
    AimDepthState a, b;
    UpdateAimDepth(a, 0.1f, 8.f, 1.f / 240);
    UpdateAimDepth(b, 0.1f, 8.f, 1.f / 240);
    for (int i = 0; i < 4; ++i) UpdateAimDepth(a, 0.2f, 8.f, 1.f / 240);
    for (int i = 0; i < 3; ++i) UpdateAimDepth(b, kNoDepthSample, 8.f, 1.f / 240);
    UpdateAimDepth(b, 0.2f, 8.f, 1.f / 240);
    CheckClose("240 fps", a.invW, 0.125, 0.125, 1e-5);
    CheckClose("240 fps, every fourth frame", b.invW, 0.125, 0.125, 1e-5);

    // Sweeping across the sky holds the last thing touched.
    AimDepthState sweep;
    for (int i = 0; i < 30; ++i) UpdateAimDepth(sweep, 0.3f, 8.f, 1.f / 60);
    for (int i = 0; i < 60; ++i) UpdateAimDepth(sweep, 0.f, 8.f, 1.f / 60);
    CheckTrue("across the sky, held", sweep.invW == 0.3f);
    sweep.Reset();
    CheckTrue("reset", !sweep.have && AimDepthInvW(sweep, 8.f) == 0.125f);
}

static void TestOverlayClamp()
{
    printf("overlay clamp\n");
    const float W = 1920.f, c = 10.f;
    // Symmetric, s = 0.05: an object at a hundredth of the convergence is far past the near limit in both eyes.
    float eL, eR;
    EyeSeparations(0.05f, EyeSymmetric, eL, eR);
    const float nearInv = 10.f;
    CheckTrue("near, left eye, positive shift", CrosshairPixelOffset(eL, c, nearInv, W) > 288.f);
    CheckClose("near, left: the near limit", ClampedOverlayOffset(eL, c, nearInv, W, EyeSymmetric), 288.0, 288.0, 1e-6);
    CheckClose("near, right: the near limit", ClampedOverlayOffset(eR, c, nearInv, W, EyeSymmetric), -288.0, 288.0, 1e-6);
    // Behind: only a separation past the limit reaches it.
    EyeSeparations(0.3f, EyeSymmetric, eL, eR);
    CheckClose("behind, left: the behind limit", ClampedOverlayOffset(eL, c, 0.f, W, EyeSymmetric), -96.0, 96.0, 1e-6);
    CheckClose("behind, right: the behind limit", ClampedOverlayOffset(eR, c, 0.f, W, EyeSymmetric), 96.0, 96.0, 1e-6);
    CheckClose("behind, just past the plane", ClampedOverlayOffset(eR, c, 0.099f, W, EyeSymmetric),
               CrosshairPixelOffset(eR, c, 0.099f, W), 96.0, 1e-6);
    // Swapped eyes (negative e): the same limits, opposite signs.
    EyeSeparations(-0.05f, EyeSymmetric, eL, eR);
    CheckClose("swapped, near, left", ClampedOverlayOffset(eL, c, nearInv, W, EyeSymmetric), -288.0, 288.0, 1e-6);
    CheckClose("swapped, near, right", ClampedOverlayOffset(eR, c, nearInv, W, EyeSymmetric), 288.0, 288.0, 1e-6);
    EyeSeparations(-0.3f, EyeSymmetric, eL, eR);
    CheckClose("swapped, behind, left", ClampedOverlayOffset(eL, c, 0.f, W, EyeSymmetric), 96.0, 96.0, 1e-6);
    CheckClose("swapped, behind, right", ClampedOverlayOffset(eR, c, 0.f, W, EyeSymmetric), -96.0, 96.0, 1e-6);
    // Within the limits nothing changes, either side of the plane.
    EyeSeparations(0.05f, EyeSymmetric, eL, eR);
    const float invs[] = { 0.f, 0.05f, 0.1f, 0.2f, 0.5f };
    for (float iw : invs)
    {
        CheckTrue("within, left",
                  ClampedOverlayOffset(eL, c, iw, W, EyeSymmetric) == CrosshairPixelOffset(eL, c, iw, W));
        CheckTrue("within, right",
                  ClampedOverlayOffset(eR, c, iw, W, EyeSymmetric) == CrosshairPixelOffset(eR, c, iw, W));
    }
    // Explicit limits, and a non-positive convergence is never in front.
    CheckClose("explicit near limit", ClampOverlayShift(-500.f, W, c, 1.f, 0.1f, 0.02f), -192.0, 192.0, 1e-6);
    CheckClose("explicit behind limit", ClampOverlayShift(500.f, W, c, 0.01f, 0.1f, 0.02f), 38.4, 38.4, 1e-5);
    CheckClose("negative convergence: behind", ClampOverlayShift(500.f, W, -5.f, 0.5f), 96.0, 96.0, 1e-6);
    CheckClose("zero convergence: behind", ClampOverlayShift(-500.f, W, 0.f, 0.5f), -96.0, 96.0, 1e-6);

    // One-eye modes: the moving eye's limits double, so the pair is limited alike in every mode.
    CheckTrue("limit scale", OverlayLimitScale(EyeSymmetric) == 1.f && OverlayLimitScale(EyeRightOnly) == 2.f &&
                             OverlayLimitScale(EyeLeftOnly) == 2.f);
    const float seps[] = { 0.05f, 0.08f, 0.3f };
    const float pairInvs[] = { 0.f, 0.05f, 0.2f, 0.5f, 1.f, 10.f };
    for (float s : seps) for (float iw : pairInvs)
    {
        float pair[3];
        for (int mode = 0; mode < 3; ++mode)
        {
            float l, r;
            EyeSeparations(s, (EyeMode)mode, l, r);
            pair[mode] = ClampedOverlayOffset(r, c, iw, W, (EyeMode)mode) -
                         ClampedOverlayOffset(l, c, iw, W, (EyeMode)mode);
        }
        CheckClose("right only: the pair as in symmetric", pair[1], pair[0], fabs(pair[0]) + 1.0, 1e-5);
        CheckClose("left only: the pair as in symmetric", pair[2], pair[0], fabs(pair[0]) + 1.0, 1e-5);
    }
    float l, r;
    EyeSeparations(0.08f, EyeRightOnly, l, r);
    CheckTrue("right only, behind, under the pair's limit: unclamped",
              ClampedOverlayOffset(r, c, 0.f, W, EyeRightOnly) == CrosshairPixelOffset(r, c, 0.f, W));
    CheckTrue("right only: the still eye stays still", ClampedOverlayOffset(l, c, 10.f, W, EyeRightOnly) == 0.f);
}

int main()
{
    TestAcDisabled();
    TestAcSteadyState();
    TestAcApproachRecession();
    TestAcCutToCloseUp();
    TestAcCutAway();
    TestAcOscillation();
    TestAcDropouts();
    TestAcWallThenSky();
    TestNearPlaneFloor();
    TestAcBudgetFloorManual();
    TestAcCeilingFuzz();
    TestAcFrameRate();
    TestAutofocus();
    TestCrosshairOffsets();
    TestAimSmoothing();
    TestOverlayClamp();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

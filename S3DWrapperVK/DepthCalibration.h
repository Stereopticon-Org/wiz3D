/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The depth map of a game whose projection the layer never sees (the shader path: DetectInverseMatrix 0, most
// emulators), measured from the stereo pair itself (DepthSourceVK.cpp). Pure math, no Vulkan, no Windows, so
// TestsPack\VkStereoPathTest runs this code as is.
//
// The layer shifts the right eye in clip space, x += e * (w - c), with values it knows. A horizontal shift changes
// neither z nor w, so one surface point stores the SAME depth D in both eyes, and the right eye's image of it lies
// e * (1 - c * invW) * W / 2 pixels to the right of the left eye's (W the viewport width, invW = 1 / w). For any
// perspective projection invW = a + b * D, so the disparity between the two eyes' DEPTH images is a straight line in D:
//
//     disp(D) = K * (1 - c * (a + b * D)),   K = e * W / (2 * step)  (the disparity of infinity, in samples)
//
// and measuring it gives a and b with no knowledge of the projection, its depth direction, its depth range or its
// near and far planes.
//
// Measuring: a few full-width rows of stored depth from both eyes. Only features a match can locate are used:
//   slope    an interval of a smoothly sloped surface (both neighbours step the same way, within 3x): the right row is
//            searched for an interval of the same slope (within 3x) bracketing its mid value, and the crossing is
//            interpolated (exact on a plane, whose stored depth is affine in screen x)
//   edge     a step that is no slope (a silhouette, or a step of a quantised D16/D24 staircase): the right row is
//            searched for a step the same way whose one side holds the same value; once anchored on each side. An
//            occluding edge moves with its foreground, so the anchor on the background side is an outlier by design
//            and the pair weighs as one vote.
// Flat stretches (the sky, the clear value, a wall facing the camera) locate nothing and are never matched. A feature
// whose value is found at more than one place in the search window (repeated or periodic structure) is dropped: a
// vote is cast only for a unique match. The window covers everything from infinity (disp K) to c * invW = 6
// (objects at a sixth of the convergence distance).
//
// Fitting, robust to what does not obey the line (occlusions, draws the layer leaves unshifted: HUD, pinned
// full-screen passes, unit-w draws; VKNearClamp's floor): votes are binned by disparity and each bin's weight capped,
// so no single cluster (a HUD element, anything at one depth) outvotes a scene spread over depth. A first-person weapon
// drawn at its own separation and convergence (VKViewModel) obeys a line the scene's map fixes, so with its multipliers
// given each vote is also read as the weapon's, at half weight (the scene's reading is the likelier). Then
//   pinned   invW = b * (D - Dfar): far is where the disparity is all of K. Exact for an infinite far plane, off by
//            1 / far otherwise. Tried with Dfar at each end of the viewport's depth range (standard and reversed
//            depth); the best line through the pin is the maximum of a weighted interval coverage in b (a sweep).
//   free     invW = a + b * D (RANSAC from vote pairs, deterministic), the fallback when the pinned line does not
//            explain the rows: taken only when it explains a fifth more, and its far plane is at least 20 near planes
//            away.
// Both are refined by weighted least squares on their inliers.
//
// A frame's fit is accepted only with evidence: enough unique matches, enough inlier weight, most of the votes
// explained, the inliers spread over a range of disparity (everything at about one depth fits a line through either
// end of the range: not even the direction of depth is known), some of the scene explained between 2 and 10
// convergence distances away (where a line's slope shows), no second line of the same kind explaining what the fit
// leaves nearly as well (two projections in one buffer: split screen), with a weapon reading neither of the two maps
// that explain the same votes read the other way nearly as well, and a plausible map (positive at the near end, about
// 0 at the far end, no inlier behind the camera). Otherwise the frame says why and nothing is learned from it. What no
// frame can settle: rows almost all (over about nine tenths of the match weight) of one population drawn on a line
// through the pin that is not the scene's (a VKViewModel weapon at full separation filling the view) read as the
// scene. The Tracker trusts a map only once several accepted frames agree (their median), and keeps checking it: a
// map that stops explaining the rows of several checks in a row is dropped and re-learned from the checks that missed.

#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <vector>

namespace wiz3d {
namespace vk {
namespace depthcal {

const int    kRows              = 8;      // rows per calibration frame, spread over the middle half of the height
const int    kRowSamples        = 2048;   // samples per row at most (a wider span is stepped)
const int    kMinRowSamples     = 64;
const int    kSlopesPerRow      = 128;    // slope features matched per row at most, evenly spread
const int    kEdgesPerRow       = 96;     // edge features likewise
const double kPopOut            = 5.0;    // the search reaches disp = -kPopOut * K: c * invW up to 1 + kPopOut
const double kMinDisparityAtInf = 3.0;    // |K| below this many samples: the separation is too small to measure
const int    kMinMatches        = 48;     // unique matches a frame needs
const double kMinInlierWeight   = 40.0;   // capped vote weight the fit must explain
const double kMinInlierFraction = 0.35;   // of all capped vote weight
const double kMinSpanSamples    = 10.0;   // inliers' disparity, 10th to 90th percentile, at least this...
const double kMinSpanOfK        = 0.04;   // ...and this fraction of |K|
const double kMaxSecondLine     = 0.6;    // a line explaining the rest with this fraction of the best's weight: ambiguous
const double kMinFarWeight      = 5.0;    // inlier weight between 2 and 10 convergence distances away, at least this...
const double kMinFarFraction    = 0.1;    // ...and this fraction of the inliers
const double kFreeFitGain       = 1.2;    // the free fit replaces the pinned one only explaining this much more
const double kFreeFarMax        = 0.05;   // a free fit's far end at most this fraction of its near end (far >= 20 near)
const double kAgree             = 0.03;   // two maps agree within this fraction of the near end's invW
const int    kHistory           = 5;      // accepted fits kept
const int    kAgreeing          = 3;      // of which this many must agree with their median
const int    kMissesToLose      = 3;      // checks in a row the map fails before it is dropped
const double kExplainsAsWell    = 0.7;    // the map still explains a check if it covers this much of the check's own fit

// One calibration frame: `rows` rows of `count` stored depths per eye, the same pixels in both, `step` pixels apart.
struct Rows
{
    const float* left;       // rows * count, row-major
    const float* right;
    int    rows, count;
    double K;                // e * viewport width / (2 * step): right minus left for a point at infinity, in samples
    double convergence;      // c the frame was drawn with
    double minDepth, maxDepth;   // the viewport depth range the pass's draws used: the depth ends the pin is tried at
    double quantum;          // the format's depth step: 1/65535 (D16), 1/16777215 (D24), 0 (D32F)
    // VKViewModel's multipliers of e and c for the first-person weapon (1, 1: none). Its pixels obey a line of their
    // own, disp = K * vmSep * (1 - c * vmConv * invW), which a scene map fixes: each match is also read that way, so
    // the weapon supports the scene's map instead of rivalling it.
    double vmSep = 1.0, vmConv = 1.0;
};

struct Map { double a, b; };   // invW = a + b * stored depth

enum FitKind { FitNone = 0, FitPinned = 1, FitFree = 2 };

inline const char* FitName(int f) { return f == FitPinned ? "pinned" : (f == FitFree ? "free" : "none"); }

struct FrameResult
{
    bool        accepted = false;
    const char* why = "";          // the reason when not accepted
    Map         map = { 0.0, 0.0 };
    int         fit = FitNone;
    int         matches = 0;       // unique matches (votes)
    int         ambiguous = 0;     // features with more than one match, dropped
    double      votes = 0.0;       // capped vote weight
    double      inliers = 0.0;     // ... the fit explains
    double      span = 0.0;        // inliers' disparity, 10th to 90th percentile, samples
    double      second = 0.0;      // the best other line's weight over what the fit leaves, as a fraction of its own
    double      nearInvW = 0.0, farInvW = 0.0;   // the map at the near and far ends of the depth range
    double      currentInliers = 0.0;   // weight the map passed in explains (0 when none)
};

// Scratch the estimator reuses between frames (no allocation once warm).
struct Scratch
{
    // A match: stored depth d, right minus left disp (samples), tolerance, weight; disp2 / tol2 the same match read as
    // the first-person weapon's (VKViewModel): the disparity the scene would have at d (tol2 0: no such reading).
    struct Vote { double d, disp, tol, w, disp2, tol2; };
    std::vector<Vote>  votes, rest;
    std::vector<int>   slopes, edges;
    std::vector<float> rlo, rhi;      // the right row's intervals: smaller and larger end
    std::vector<uint8_t> rkind;       // ... and their Kind
    std::vector<std::pair<double, double>> events;
    std::vector<std::pair<double, double>> pct;
};

namespace detail {

// Finiteness from the bits, which /fp:fast cannot optimise away.
inline bool Finite(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof u);
    return (u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

// Two stored depths this close are the same surface point: half the format's step (D16 and D24 store exact
// multiples), plus a few float ulps of a D32F value (not below 1e-3: reversed-Z's far values are tiny but exact).
inline double Tol(double v, double q)
{
    const double m = fabs(v) > 1e-3 ? fabs(v) : 1e-3;
    return 0.5 * q + 4.8e-7 * m;
}

// Interval i of a row (samples i and i+1): 0 flat, 1 a smooth slope, 2 a step (an edge, or a staircase step).
inline int Kind(const float* r, int n, int i, double q)
{
    const double d = (double)r[i + 1] - (double)r[i];
    if (fabs(d) <= Tol(fabs((double)r[i]) > fabs((double)r[i + 1]) ? r[i] : r[i + 1], q)) return 0;
    if (i < 1 || i + 2 >= n) return 2;
    const double dl = (double)r[i] - (double)r[i - 1], dr = (double)r[i + 2] - (double)r[i + 1];
    const bool l = dl * d > 0.0 && fabs(dl) * 3.0 >= fabs(d) && fabs(dl) <= 3.0 * fabs(d);
    const bool rr = dr * d > 0.0 && fabs(dr) * 3.0 >= fabs(d) && fabs(dr) <= 3.0 * fabs(d);
    return l && rr ? 1 : 2;
}

// Up to `cap` of `v`, evenly spread.
inline void Thin(std::vector<int>& v, int cap)
{
    const int n = (int)v.size();
    if (n <= cap) return;
    for (int k = 0; k < cap; ++k) v[k] = v[(int)((long long)k * n / cap)];
    v.resize(cap);
}

// The votes of one row pair.
inline void RowVotes(const float* L, const float* R, int n, double K, double q, Scratch& s, int& ambiguous)
{
    const double lo = (K > 0.0 ? -kPopOut * K : K) - 2.0, hi = (K > 0.0 ? K : -kPopOut * K) + 2.0;
    s.slopes.clear();
    s.edges.clear();
    for (int i = 0; i + 1 < n; ++i)
    {
        const int k = Kind(L, n, i, q);
        if (k == 1) s.slopes.push_back(i);
        else if (k == 2) s.edges.push_back(i);
    }
    Thin(s.slopes, kSlopesPerRow);
    Thin(s.edges, kEdgesPerRow);
    s.rlo.resize(n);
    s.rhi.resize(n);
    s.rkind.resize(n);
    for (int j = 0; j + 1 < n; ++j)
    {
        s.rlo[j] = R[j] < R[j + 1] ? R[j] : R[j + 1];
        s.rhi[j] = R[j] < R[j + 1] ? R[j + 1] : R[j];
        s.rkind[j] = (uint8_t)Kind(R, n, j, q);
    }
    const float* rlo = s.rlo.data();
    const float* rhi = s.rhi.data();
    const uint8_t* rkind = s.rkind.data();

    for (int i : s.slopes)
    {
        const double a0 = L[i], a1 = L[i + 1], m = 0.5 * (a0 + a1), dL = a1 - a0, t = Tol(m, q);
        const float mHi = (float)(m + t), mLo = (float)(m - t);
        const double x = i + 0.5;
        const int j0 = (std::max)(0, (int)floor(x + lo)), j1 = (std::min)(n - 2, (int)ceil(x + hi));
        int found = 0;
        double pos = 0.0;
        for (int j = j0; j <= j1; ++j)
        {
            if (rlo[j] > mHi || rhi[j] < mLo || !rkind[j]) continue;
            const double r0 = R[j], r1 = R[j + 1];
            const double dR = r1 - r0;
            if (dR * dL <= 0.0 || fabs(dR) * 3.0 < fabs(dL) || fabs(dR) > 3.0 * fabs(dL)) continue;
            double f = (m - r0) / dR;
            f = f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
            const double xr = j + f;
            if (found && fabs(xr - pos) <= 1.5) continue;   // the same crossing, met from the next interval
            if (++found > 1) break;
            pos = xr;
        }
        if (found == 1)
        {
            // Position error: the values' tolerance over the slope, plus the sub-sample rounding of the rows.
            const double tol = (std::min)(2.0, 0.35 + 2.0 * (t + q) / fabs(dL));
            s.votes.push_back({ m, pos - x, tol, 1.0, 0.0, 0.0 });
        }
        else if (found > 1) ++ambiguous;
    }

    for (int i : s.edges)
    {
        const double a = L[i], b = L[i + 1], jump = b - a;
        // A sloped side is sampled at another point of its slope in the other eye: up to one step of it more.
        const double tA = Tol(a, q) + (i >= 1 ? (std::min)(fabs((double)L[i] - (double)L[i - 1]), 0.5 * fabs(jump)) : 0.0);
        const double tB = Tol(b, q) + (i + 2 < n ? (std::min)(fabs((double)L[i + 2] - (double)L[i + 1]), 0.5 * fabs(jump)) : 0.0);
        const double x = i + 0.5;
        const int j0 = (std::max)(0, (int)floor(x + lo)), j1 = (std::min)(n - 2, (int)ceil(x + hi));
        for (int side = 0; side < 2; ++side)
        {
            const double v = side ? b : a, t = side ? tB : tA;
            int found = 0;
            double pos = 0.0;
            const float* rs = side ? R + 1 : R;
            const float vHi = (float)(v + t), vLo = (float)(v - t);
            for (int j = j0; j <= j1; ++j)
            {
                if (rs[j] > vHi || rs[j] < vLo || rkind[j] != 2) continue;
                const double dR = (double)R[j + 1] - (double)R[j];
                if (dR * jump <= 0.0) continue;
                const double xr = j + 0.5;
                if (found && fabs(xr - pos) <= 1.5) continue;
                if (++found > 1) break;
                pos = xr;
            }
            if (found == 1) s.votes.push_back({ v, pos - x, 1.0, 0.5, 0.0, 0.0 });
            else if (found > 1) ++ambiguous;
        }
    }
}

// Bins of disparity |K| / 32 wide (at least a sample) keep at most kBinCap weight each.
const double kBinCap = 16.0;

inline double CapWeights(std::vector<Scratch::Vote>& v, double K)
{
    std::sort(v.begin(), v.end(), [](const Scratch::Vote& x, const Scratch::Vote& y) { return x.disp < y.disp; });
    const double bw = (std::max)(1.0, fabs(K) / 32.0);
    double total = 0.0;
    size_t i = 0;
    while (i < v.size())
    {
        const double bin = floor(v[i].disp / bw);
        size_t j = i;
        double w = 0.0;
        while (j < v.size() && floor(v[j].disp / bw) == bin) w += v[j++].w;
        if (w > kBinCap)
            for (size_t k = i; k < j; ++k) v[k].w *= kBinCap / w;
        total += (std::min)(w, kBinCap);
        i = j;
    }
    return total;
}

// Which reading of a vote the line disp = alpha + beta * D explains: 1 the scene's, 2 the weapon's (a vote read as
// the weapon's carries the disparity the scene would have at the same depth), 0 neither.
inline int Reading(const Scratch::Vote& x, double alpha, double beta)
{
    const double r = alpha + beta * x.d;
    if (fabs(r - x.disp) <= x.tol) return 1;
    if (x.tol2 > 0.0 && fabs(r - x.disp2) <= x.tol2) return 2;
    return 0;
}

// A match explained only as the weapon's counts this much: the scene's own reading is the likelier one, so a map
// that explains the scene as the weapon (the same votes, read the other way) cannot tie with the right one.
const double kWeaponReading = 0.35;

inline double Score(const std::vector<Scratch::Vote>& v, double alpha, double beta)
{
    double s = 0.0;
    for (const Scratch::Vote& x : v)
    {
        const int rd = Reading(x, alpha, beta);
        if (rd) s += rd == 1 ? x.w : kWeaponReading * x.w;
    }
    return s;
}

// Weighted least squares on the inliers of (alpha, beta), each in the reading the line explains, three rounds.
// Pinned: alpha = K - beta * pin.
inline void Refine(const std::vector<Scratch::Vote>& v, bool pinned, double pin, double K, double& alpha, double& beta)
{
    for (int it = 0; it < 3; ++it)
    {
        double sw = 0.0, sd = 0.0, sy = 0.0, num = 0.0, den = 0.0;
        for (const Scratch::Vote& x : v)
        {
            const int rd = Reading(x, alpha, beta);
            if (!rd) continue;
            const double y = rd == 1 ? x.disp : x.disp2, t = rd == 1 ? x.tol : x.tol2, w = x.w / (t * t);
            sw += w; sd += w * x.d; sy += w * y;
            num += w * (x.d - pin) * (y - K);
            den += w * (x.d - pin) * (x.d - pin);
        }
        if (sw <= 0.0) return;
        if (pinned)
        {
            if (!(den > 0.0)) return;
            beta = num / den;
            alpha = K - beta * pin;
        }
        else
        {
            const double md = sd / sw, my = sy / sw;
            double sdd = 0.0, sdy = 0.0;
            for (const Scratch::Vote& x : v)
            {
                const int rd = Reading(x, alpha, beta);
                if (!rd) continue;
                const double y = rd == 1 ? x.disp : x.disp2, t = rd == 1 ? x.tol : x.tol2, w = x.w / (t * t);
                sdd += w * (x.d - md) * (x.d - md);
                sdy += w * (x.d - md) * (y - my);
            }
            if (!(sdd > 0.0)) return;
            beta = sdy / sdd;
            alpha = my - beta * md;
        }
    }
}

// The line through (pin, K) covering the most vote weight: each vote admits the betas within its tolerance, a closed
// interval; the best beta is the middle of the most-covered stretch. Only betas giving invW >= 0 over the depth
// range are considered (sigma: the sign that range needs beta not to have). Returns the coverage.
inline double PinnedSweep(const std::vector<Scratch::Vote>& v, double K, double pin, double sigma,
                          std::vector<std::pair<double, double>>& ev, double& bestBeta)
{
    ev.clear();
    for (const Scratch::Vote& x : v)
    {
        const double u = x.d - pin;
        if (fabs(u) < 1e-12) continue;
        // Each reading admits an interval, the weapon's at its lesser weight; a vote counts once, so two that overlap
        // are one at the scene's weight.
        double lo[2], hi[2], wt[2];
        int k = 0;
        for (int rd = 0; rd < 2; ++rd)
        {
            const double y = rd ? x.disp2 : x.disp, t = rd ? x.tol2 : x.tol;
            if (!(t > 0.0)) continue;
            const double b = (y - K) / u, h = t / fabs(u);
            double l = b - h, r = b + h;
            if (sigma > 0.0) { if (l > 0.0) continue; if (r > 0.0) r = 0.0; }
            else             { if (r < 0.0) continue; if (l < 0.0) l = 0.0; }
            if (k == 1 && l <= hi[0] && r >= lo[0]) { lo[0] = (std::min)(lo[0], l); hi[0] = (std::max)(hi[0], r); wt[0] = x.w; continue; }
            lo[k] = l; hi[k] = r; wt[k] = rd ? kWeaponReading * x.w : x.w; ++k;
        }
        for (int i = 0; i < k; ++i)
        {
            ev.push_back({ lo[i], wt[i] });
            ev.push_back({ hi[i], -wt[i] });
        }
    }
    // Openings before closings at one position: the intervals are closed.
    std::sort(ev.begin(), ev.end(), [](const std::pair<double, double>& a, const std::pair<double, double>& b)
              { return a.first < b.first || (a.first == b.first && a.second > b.second); });
    double cur = 0.0, best = 0.0;
    bestBeta = 0.0;
    for (size_t i = 0; i < ev.size(); ++i)
    {
        cur += ev[i].second;
        if (cur > best + 1e-12 && i + 1 < ev.size())
        {
            best = cur;
            bestBeta = 0.5 * (ev[i].first + ev[i + 1].first);
        }
    }
    return best;
}

// Deterministic pseudo-random indices for RANSAC.
inline uint32_t Lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

// The free line covering the most vote weight, from pairs of votes; hypotheses are scored on every k-th vote (about
// 400 of them), the winner on all. Returns its coverage.
inline double FreeRansac(const std::vector<Scratch::Vote>& v, int hypotheses, double& alpha, double& beta)
{
    const size_t n = v.size();
    double best = -1.0;
    alpha = beta = 0.0;
    if (n < 2) return 0.0;
    const size_t k = n > 400 ? n / 400 : 1;
    uint32_t seed = 0x9E3779B9u;
    for (int h = 0; h < hypotheses; ++h)
    {
        const Scratch::Vote& p = v[Lcg(seed) % n];
        const uint32_t pr = Lcg(seed);
        const Scratch::Vote& r = v[Lcg(seed) % n];
        const uint32_t rr = Lcg(seed);
        // Either reading of each (the weapon's a quarter of the time).
        const double py = p.tol2 > 0.0 && (pr & 3) == 0 ? p.disp2 : p.disp, ry = r.tol2 > 0.0 && (rr & 3) == 0 ? r.disp2 : r.disp;
        const double dd = r.d - p.d;
        if (fabs(dd) < 1e-9 || fabs(ry - py) < 2.0) continue;
        const double b = (ry - py) / dd, a = py - b * p.d;
        double sc = 0.0;
        for (size_t i = 0; i < n; i += k)
        {
            const int rd = Reading(v[i], a, b);
            if (rd) sc += rd == 1 ? v[i].w : kWeaponReading * v[i].w;
        }
        if (sc > best) { best = sc; alpha = a; beta = b; }
    }
    return best > 0.0 ? Score(v, alpha, beta) : 0.0;
}

// The inliers' disparity from the 10th to the 90th weight percentile.
inline double InlierSpan(const std::vector<Scratch::Vote>& v, double alpha, double beta, std::vector<std::pair<double, double>>& pct)
{
    pct.clear();
    double total = 0.0;
    for (const Scratch::Vote& x : v)
    {
        const int rd = Reading(x, alpha, beta);
        if (rd) { pct.push_back({ rd == 1 ? x.disp : x.disp2, x.w }); total += x.w; }
    }
    if (pct.empty() || !(total > 0.0)) return 0.0;
    std::sort(pct.begin(), pct.end());
    double acc = 0.0, p10 = pct.front().first, p90 = pct.back().first;
    bool have10 = false;
    for (const std::pair<double, double>& e : pct)
    {
        acc += e.second;
        if (!have10 && acc >= 0.1 * total) { p10 = e.first; have10 = true; }
        if (acc >= 0.9 * total) { p90 = e.first; break; }
    }
    return p90 - p10;
}

inline double Median(double* x, int n)
{
    std::sort(x, x + n);
    return n & 1 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

}   // namespace detail

// The line disp = alpha + beta * D of a map at this frame's K and c, and back.
inline void LineOfMap(const Map& m, double K, double c, double& alpha, double& beta)
{
    alpha = K * (1.0 - c * m.a);
    beta = -K * c * m.b;
}

inline Map MapOfLine(double alpha, double beta, double K, double c)
{
    Map m;
    m.a = (1.0 - alpha / K) / c;
    m.b = -beta / (K * c);
    return m;
}

// One frame: votes, the pinned and free fits, the evidence checks. `current` (may be null): the map now in use, whose
// explained weight is reported as out.currentInliers.
inline void EstimateFrame(const Rows& in, const Map* current, FrameResult& out, Scratch& s)
{
    using namespace detail;
    out = FrameResult();
    const double K = in.K, c = in.convergence;
    if (!(c > 0.0) || !Finite(c)) { out.why = "convergence is not positive"; return; }
    if (!(fabs(K) >= kMinDisparityAtInf) || !Finite(K)) { out.why = "separation too small to measure"; return; }
    if (in.count < kMinRowSamples || in.rows < 1) { out.why = "rows too short"; return; }
    if (!(in.maxDepth != in.minDepth)) { out.why = "no depth range"; return; }

    s.votes.clear();
    int ambiguous = 0;
    for (int r = 0; r < in.rows; ++r)
        RowVotes(in.left + (size_t)r * in.count, in.right + (size_t)r * in.count, in.count, K, in.quantum, s, ambiguous);
    out.matches = (int)s.votes.size();
    out.ambiguous = ambiguous;
    if (out.matches < kMinMatches) { out.why = "too few matches"; return; }
    out.votes = CapWeights(s.votes, K);
    // The weapon's reading: invW = (1 - disp / (K * vmSep)) / (c * vmConv) gives the scene's disparity at that depth,
    // K * (1 - (1 - disp / (K * vmSep)) / vmConv); its tolerance scales by 1 / (vmSep * vmConv). None when the weapon
    // is drawn like everything else, or so flat its reading would admit anything.
    const double vs = in.vmSep, vc = in.vmConv;
    const bool weaponReading = Finite(vs) && Finite(vc) && (vs != 1.0 || vc != 1.0) && fabs(vs * vc) >= 0.05;
    if (weaponReading)
        for (Scratch::Vote& x : s.votes)
        {
            x.disp2 = K * (1.0 - (1.0 - x.disp / (K * vs)) / vc);
            x.tol2 = x.tol / fabs(vs * vc);
        }

    if (current)
    {
        double ca, cb;
        LineOfMap(*current, K, c, ca, cb);
        out.currentInliers = Score(s.votes, ca, cb);
    }

    // Pinned at either end of the depth range: invW = 0 there, the map's sign such that invW >= 0 across the range.
    double pAlpha = 0.0, pBeta = 0.0, pScore = 0.0, pPin = 0.0, pSigma = 0.0;
    for (int e = 0; e < 2; ++e)
    {
        const double pin = e ? in.maxDepth : in.minDepth, other = e ? in.minDepth : in.maxDepth;
        const double sigma = (other - pin) * K > 0.0 ? 1.0 : -1.0;
        double beta;
        if (!(PinnedSweep(s.votes, K, pin, sigma, s.events, beta) > 0.0)) continue;
        double alpha = K - beta * pin;
        Refine(s.votes, true, pin, K, alpha, beta);
        const double sc = Score(s.votes, alpha, beta);
        if (sc > pScore) { pScore = sc; pAlpha = alpha; pBeta = beta; pPin = pin; pSigma = sigma; }
    }
    double fAlpha = 0.0, fBeta = 0.0;
    double fScore = FreeRansac(s.votes, 600, fAlpha, fBeta);
    if (fScore > 0.0)
    {
        Refine(s.votes, false, 0.0, K, fAlpha, fBeta);
        fScore = Score(s.votes, fAlpha, fBeta);
    }
    const bool useFree = fScore >= kFreeFitGain * pScore + 4.0;
    const double alpha = useFree ? fAlpha : pAlpha, beta = useFree ? fBeta : pBeta;
    out.fit = useFree ? FitFree : FitPinned;
    out.inliers = useFree ? fScore : pScore;
    out.map = MapOfLine(alpha, beta, K, c);
    const double va = out.map.a + out.map.b * in.minDepth, vb = out.map.a + out.map.b * in.maxDepth;
    out.nearInvW = va > vb ? va : vb;
    out.farInvW = va > vb ? vb : va;

    if (!(out.inliers >= kMinInlierWeight)) { out.why = "too few inliers"; return; }
    if (!(out.inliers >= kMinInlierFraction * out.votes)) { out.why = "the line explains too little of the rows"; return; }
    out.span = InlierSpan(s.votes, alpha, beta, s.pct);
    // Two free parameters need twice the spread.
    const double spanNeeded = (useFree ? 2.0 : 1.0) * (std::max)(kMinSpanSamples, kMinSpanOfK * fabs(K));
    if (!(out.span >= spanNeeded)) { out.why = "inliers span too little depth"; return; }
    // The scene reaches behind the screen plane, and the map must explain some of it as the scene between 2 and 10
    // convergence distances away (c * invW from 0.1 to 0.5: disparity from a tenth to half of K's short of K), where
    // a line's slope shows. Farther still, every line through the pin agrees; a population drawn nearer on a line of
    // its own (a weapon taken for the scene) has nothing there.
    {
        double farWeight = 0.0;
        for (const Scratch::Vote& x : s.votes)
            if (Reading(x, alpha, beta) == 1 && fabs(x.disp - K) <= 0.5 * fabs(K) && fabs(x.disp - K) >= 0.1 * fabs(K)) farWeight += x.w;
        if (!(farWeight >= (std::max)(kMinFarWeight, kMinFarFraction * out.inliers))) { out.why = "nothing far explained"; return; }
    }

    // A second line of the same kind (through the same pin, or free): the best over the votes this fit leaves clearly
    // apart (by three tolerances and two samples in every reading, so near misses, and the far-plane rule's pixels a
    // sample off a finite projection's line, are no second line). Another population that could be the scene under
    // the same assumption (a HUD cluster, a repeat the uniqueness test missed) explaining nearly as much makes the
    // frame ambiguous.
    s.rest.clear();
    for (const Scratch::Vote& x : s.votes)
    {
        const double r = alpha + beta * x.d;
        if (fabs(r - x.disp) > (std::max)(3.0 * x.tol, 2.0) &&
            (!(x.tol2 > 0.0) || fabs(r - x.disp2) > (std::max)(3.0 * x.tol2, 2.0)))
            s.rest.push_back(x);
    }
    double second = 0.0, a2, b2;
    if (useFree) second = FreeRansac(s.rest, 300, a2, b2);
    else second = PinnedSweep(s.rest, K, pPin, pSigma, s.events, b2);
    out.second = second / out.inliers;
    if (out.second > kMaxSecondLine) { out.why = "ambiguous: a second line explains the rest"; return; }
    // With a weapon reading, two maps explain the same votes read the other way: the one whose weapon line is this
    // map's scene line (the scene taken for the weapon), and the one whose scene line is this map's weapon line (the
    // weapon taken for the scene). Either explaining nearly as much is a frame that cannot tell scene from weapon.
    if (weaponReading)
    {
        const double S = vs, C = vc;
        Map alt[2];
        alt[0].a = (1.0 - (1.0 - c * out.map.a) / S) / (c * C);
        alt[0].b = out.map.b / (S * C);
        alt[1].a = (1.0 - S * (1.0 - c * C * out.map.a)) / c;
        alt[1].b = S * C * out.map.b;
        for (const Map& m : alt)
        {
            double aa, bb;
            LineOfMap(m, K, c, aa, bb);
            out.second = (std::max)(out.second, Score(s.votes, aa, bb) / out.inliers);
        }
        if (out.second > kMaxSecondLine) { out.why = "ambiguous: the scene and the weapon read either way"; return; }
    }
    // A free fit is the fallback for a pin that does not hold. When a pinned line still explains a fair share of what
    // the free one leaves, the free one may be a population of its own (anything drawn at another separation and
    // convergence is a straight line through no pin): the scene is the pinned one, which did not pass alone.
    if (useFree)
        for (int e = 0; e < 2; ++e)
        {
            const double pin = e ? in.maxDepth : in.minDepth, other = e ? in.minDepth : in.maxDepth;
            if (PinnedSweep(s.rest, K, pin, (other - pin) * K > 0.0 ? 1.0 : -1.0, s.events, b2) >=
                (std::max)(kMinInlierWeight, 0.25 * out.inliers))
            { out.why = "ambiguous: a pinned line explains what the free one leaves"; return; }
        }

    // Plausible: in front of the camera at the near end, about at infinity at the far end, nothing behind the camera.
    if (!(out.nearInvW > 0.0) || !Finite(out.nearInvW)) { out.why = "implausible map: near end not in front"; return; }
    // The far end: at infinity for a pinned fit by construction; 1 / far for a free one, a far plane at least 20 near
    // planes away (a line through no pin with a far end nearer is another population's, not a projection's).
    if (out.farInvW < -kAgree * out.nearInvW || out.farInvW > (useFree ? kFreeFarMax : 0.2) * out.nearInvW)
    { out.why = "implausible map: far end not far"; return; }
    for (const Scratch::Vote& x : s.votes)
        if (Reading(x, alpha, beta) && out.map.a + out.map.b * x.d < -kAgree * out.nearInvW)
        { out.why = "implausible map: inliers behind the camera"; return; }
    out.accepted = true;
    out.why = "";
}

// ---------------------------------------------------------------------------------------------------------------
// Frames to a map. Each accepted fit is kept as its invW at stored depth 0 and 1 (a map is a line: two values pin
// it, whatever the range or direction). Uncalibrated, the map is the median of the kept fits once kAgreeing of the
// last kHistory agree with it. Calibrated, each check either agrees (kept), explains the rows nearly as well as its
// own fit (fine), or misses; kMissesToLose misses in a row drop the map, and the fits that missed (the new scene's)
// start the next one. A check with matches the map explains almost none of misses too, so a scene whose own fits
// never pass still cannot keep a wrong map.

enum TrackerEvent { TrackNone = 0, TrackCalibrated = 1, TrackConfirmed = 2, TrackMiss = 4, TrackLost = 8 };

struct Tracker
{
    bool   calibrated = false;
    Map    map = { 0.0, 0.0 };
    int    fit = FitNone;      // of the fit that last agreed or calibrated
    double hist[kHistory][2] = {};
    int    n = 0;
    int    misses = 0;
    int    missFits = 0;       // fits kept during this run of misses (the newest ones)
    int    agreeing = 0;       // fits the map is the median of
};

namespace detail {

inline bool Agrees(const double* x, const double* ref)
{
    const double s = (std::max)(fabs(ref[0]), fabs(ref[1]));
    return fabs(x[0] - ref[0]) <= kAgree * s && fabs(x[1] - ref[1]) <= kAgree * s;
}

inline void Push(Tracker& t, const Map& m)
{
    if (t.n == kHistory)
    {
        for (int i = 1; i < kHistory; ++i) { t.hist[i - 1][0] = t.hist[i][0]; t.hist[i - 1][1] = t.hist[i][1]; }
        --t.n;
    }
    t.hist[t.n][0] = m.a;
    t.hist[t.n][1] = m.a + m.b;
    ++t.n;
}

// The median of the kept fits that agree with `ref`, when at least kAgreeing do.
inline bool MedianOfAgreeing(const Tracker& t, const double* ref, Map& out, int& count)
{
    double v0[kHistory], v1[kHistory];
    count = 0;
    for (int i = 0; i < t.n; ++i)
        if (Agrees(t.hist[i], ref)) { v0[count] = t.hist[i][0]; v1[count] = t.hist[i][1]; ++count; }
    if (count < kAgreeing) return false;
    const double m0 = Median(v0, count), m1 = Median(v1, count);
    out.a = m0;
    out.b = m1 - m0;
    return true;
}

inline bool TryCalibrate(Tracker& t)
{
    if (t.n < kAgreeing) return false;
    double v0[kHistory], v1[kHistory];
    for (int i = 0; i < t.n; ++i) { v0[i] = t.hist[i][0]; v1[i] = t.hist[i][1]; }
    const double med[2] = { Median(v0, t.n), Median(v1, t.n) };
    Map m;
    int count;
    if (!MedianOfAgreeing(t, med, m, count)) return false;
    t.calibrated = true;
    t.map = m;
    t.misses = t.missFits = 0;
    t.agreeing = count;
    return true;
}

}   // namespace detail

// Returns TrackerEvent bits (TrackLost | TrackCalibrated together: dropped and re-learned from the fits that missed).
inline int TrackerUpdate(Tracker& t, const FrameResult& r)
{
    using namespace detail;
    int ev = TrackNone;
    if (!t.calibrated)
    {
        if (!r.accepted) return ev;
        Push(t, r.map);
        if (TryCalibrate(t)) { t.fit = r.fit; ev |= TrackCalibrated; }
        return ev;
    }
    const double cur[2] = { t.map.a, t.map.a + t.map.b };
    if (r.accepted)
    {
        const double x[2] = { r.map.a, r.map.a + r.map.b };
        if (Agrees(x, cur))
        {
            Push(t, r.map);
            Map m;
            int count;
            if (MedianOfAgreeing(t, cur, m, count)) { t.map = m; t.agreeing = count; }
            t.fit = r.fit;
            t.misses = t.missFits = 0;
            return TrackConfirmed;
        }
        if (r.currentInliers >= kExplainsAsWell * r.inliers) { t.misses = t.missFits = 0; return TrackConfirmed; }
        Push(t, r.map);
        ++t.misses;
        t.missFits = (std::min)(t.missFits + 1, kHistory);
        ev |= TrackMiss;
    }
    else if (r.matches >= kMinMatches && r.votes > 0.0 && r.currentInliers < 0.15 * r.votes)
    {
        ++t.misses;
        ev |= TrackMiss;
    }
    else return ev;
    if (t.misses >= kMissesToLose)
    {
        // The fits that missed are the new scene's: they alone start the next map.
        const int keep = (std::min)(t.missFits, t.n);
        for (int i = 0; i < keep; ++i) { t.hist[i][0] = t.hist[t.n - keep + i][0]; t.hist[i][1] = t.hist[t.n - keep + i][1]; }
        t.n = keep;
        t.calibrated = false;
        t.misses = t.missFits = 0;
        t.agreeing = 0;
        ev |= TrackLost;
        if (TryCalibrate(t)) { t.fit = r.fit; ev |= TrackCalibrated; }
    }
    return ev;
}

}   // namespace depthcal
}   // namespace vk
}   // namespace wiz3d

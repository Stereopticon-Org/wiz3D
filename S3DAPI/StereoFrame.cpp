/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

#include "stdafx.h"
#include <atomic>
#include <float.h>
#include <math.h>
#include <string.h>
#include "KeyboardHook.h"
#include "StereoFrame.h"

namespace wiz3d {
namespace stereo {

namespace {

// The published depth-assist convergence and the state it was published under, in one word so a reader never pairs a
// value with the wrong state: the float's bits low, AssistKey high, 0 for none.
std::atomic<unsigned long long> s_assist(0);

unsigned ActiveIndex(const DataInput& in)
{
	return in.ActivePreset < 3 ? (unsigned)in.ActivePreset : 0u;
}

// AssistKey: kAssistKeyState is what invalidates a published value, the active preset's DepthAssist mode and the sign
// of its convergence (a marker bit keeps the word non-zero). kAssistKeyManual is the manual convergence it was
// published under, its bits folded to 28; a preset switch keeps the value (the backend's loop carries on across it).
const unsigned kAssistKeyState  = 0xF0000000u;
const unsigned kAssistKeyManual = 0x0FFFFFFFu;

unsigned AssistKey(const DataInput& in)
{
	const CameraPreset& p = in.Preset[ActiveIndex(in)];
	unsigned manual;
	memcpy(&manual, &p.Convergence, sizeof(manual));
	return 0x80000000u | (p.Convergence < 0.f ? 0x40000000u : 0u) | ((unsigned)(p.DepthAssist & 3) << 28) |
		   ((manual ^ (manual >> 28)) & kAssistKeyManual);
}

// Three significant digits, fixed point: 741, 12.5, 8.30, 0.00630.
void FormatDistance(char* buf, size_t n, float v)
{
	const float a = fabsf(v);
	int decimals = 0;
	if (a > 0.f && a < 100.f)
		decimals = 2 - (int)floorf(log10f(a));
	if (decimals > 6)
		decimals = 6;
	_snprintf_s(buf, n, _TRUNCATE, "%.*f", decimals, v);
}

}	// namespace

StereoFrame Snapshot(EyeMode mode)
{
	const DataInput& in = gInfo.Input;
	const CameraPreset& p = in.Preset[ActiveIndex(in)];
	StereoFrame f;
	// The sign rule (DataInput::Separation): the game's separation takes the active preset's convergence's sign.
	f.separation		= p.Convergence < 0.f ? -in.Separation : in.Separation;
	f.convergenceManual	= p.Convergence;
	f.depthAssist		= p.DepthAssist;
	f.budget			= in.AutoConvergenceBudget;
	f.active			= in.StereoActive;
	f.swapEyes			= in.SwapEyes;
	const float assist	= f.depthAssist != DEPTH_ASSIST_OFF ? AssistConvergence() : 0.f;
	f.convergence		= assist > 0.f ? assist : f.convergenceManual;
	if (f.active)
		EyeSeparations(f.separation, mode, f.eyeSepLeft, f.eyeSepRight);
	else
		f.eyeSepLeft = f.eyeSepRight = 0.f;
	return f;
}

void PublishAssistConvergence(float convergence)
{
	const DataInput& in = gInfo.Input;
	if (!(convergence > 0.f) || !_finite(convergence) || in.Preset[ActiveIndex(in)].DepthAssist == DEPTH_ASSIST_OFF)
	{
		s_assist.store(0);
		return;
	}
	unsigned bits;
	memcpy(&bits, &convergence, sizeof(bits));
	s_assist.store(((unsigned long long)AssistKey(in) << 32) | bits);
}

float AssistConvergence()
{
	unsigned long long v = s_assist.load();
	if (!v)
		return 0.f;
	const DataInput& in = gInfo.Input;
	const CameraPreset& p = in.Preset[ActiveIndex(in)];
	const unsigned key = (unsigned)(v >> 32), current = AssistKey(in);
	if ((key & kAssistKeyState) != (current & kAssistKeyState))
	{
		s_assist.compare_exchange_strong(v, 0ull);
		return 0.f;
	}
	// Autofocus records its ratio again from a new manual value and returns that value: until it has, render it.
	if (p.DepthAssist == DEPTH_ASSIST_AUTOFOCUS && (key & kAssistKeyManual) != (current & kAssistKeyManual))
		return 0.f;
	if (!(p.Convergence > 0.f))
		return 0.f;
	const unsigned bits = (unsigned)v;
	float published;
	memcpy(&published, &bits, sizeof(published));
	// Auto-convergence: never above the manual value, its ceiling, whatever the value was published under.
	return AssistedConvergence(p.Convergence, published, p.DepthAssist == DEPTH_ASSIST_AUTOCONVERGENCE);
}

bool NvIsActivated()
{
	return gInfo.Input.StereoActive;
}

void NvSetActivated(bool active)
{
	CriticalSectionLocker locker(gKbdHook.m_Access);
	gInfo.Input.StereoActive = active;
}

float NvGetSeparationPercent()
{
	return gInfo.Input.Separation / kNvEyeSeparation * 100.f;
}

void NvSetSeparationPercent(float percent)
{
	if (!(percent >= 0.f))
		percent = 0.f;
	float separation = percent / 100.f * kNvEyeSeparation;
	if (separation > MAX_SEPARATION)
		separation = MAX_SEPARATION;
	CriticalSectionLocker locker(gKbdHook.m_Access);
	gInfo.Input.Separation = separation;
}

float NvGetConvergence()
{
	return fabsf(gInfo.Input.GetActivePreset()->Convergence);
}

void NvSetConvergence(float convergence)
{
	if (!_finite(convergence))
		return;
	float magnitude = fabsf(convergence);
	if (magnitude < MIN_CONVERGENCE)
		magnitude = MIN_CONVERGENCE;
	if (magnitude > MAX_CONVERGENCE)
		magnitude = MAX_CONVERGENCE;
	CriticalSectionLocker locker(gKbdHook.m_Access);
	CameraPreset* p = gInfo.Input.GetActivePreset();
	p->Convergence = p->Convergence < 0.f ? -magnitude : magnitude;
}

void NvStepSeparation(int dir)
{
	CriticalSectionLocker locker(gKbdHook.m_Access);
	gInfo.Input.Separation = StepSeparation(gInfo.Input.Separation, dir);
}

void NvStepConvergence(int dir)
{
	CriticalSectionLocker locker(gKbdHook.m_Access);
	CameraPreset* p = gInfo.Input.GetActivePreset();
	p->Convergence = StepConvergence(p->Convergence, dir);
}

void FormatOsdStatus(char* buf, size_t n, const char* sep)
{
	if (!buf || !n)
		return;
	if (!sep)
		sep = " | ";
	const StereoFrame f = Snapshot(EyeSymmetric);
	char conv[32], assist[32], detail[64];
	FormatDistance(conv, _countof(conv), f.convergenceManual);
	const float assisted = f.depthAssist != DEPTH_ASSIST_OFF ? AssistConvergence() : 0.f;
	if (assisted > 0.f)
		FormatDistance(assist, _countof(assist), assisted);
	switch (f.depthAssist)
	{
	case DEPTH_ASSIST_AUTOCONVERGENCE:
		if (assisted > 0.f)
			_snprintf_s(detail, _TRUNCATE, " (auto %s, budget %.1f%%)", assist, f.budget * 100.f);
		else
			_snprintf_s(detail, _TRUNCATE, " (auto, budget %.1f%%)", f.budget * 100.f);
		break;
	case DEPTH_ASSIST_AUTOFOCUS:
		if (assisted > 0.f)
			_snprintf_s(detail, _TRUNCATE, " (focus %s)", assist);
		else
			_snprintf_s(detail, _TRUNCATE, " (focus)");
		break;
	default:
		detail[0] = '\0';
		break;
	}
	_snprintf_s(buf, n, _TRUNCATE, "Preset %u%sSep %.1f%%%sConv %s%s%s%s", ActiveIndex(gInfo.Input) + 1, sep,
				f.separation * 100.f, sep, conv, detail, f.swapEyes ? sep : "", f.swapEyes ? "Eyes Swapped" : "");
}

void FormatOsdStatusW(wchar_t* buf, size_t n, const wchar_t* sep)
{
	if (!buf || !n)
		return;
	// The line is ASCII; so is any separator a renderer uses.
	char narrowSep[32];
	size_t i = 0;
	for (const wchar_t* s = sep ? sep : L" | "; *s && i + 1 < _countof(narrowSep); ++s)
		narrowSep[i++] = *s < 0x80 ? (char)*s : '?';
	narrowSep[i] = '\0';
	char line[256];
	FormatOsdStatus(line, _countof(line), narrowSep);
	for (i = 0; line[i] && i + 1 < n; ++i)
		buf[i] = (wchar_t)(unsigned char)line[i];
	buf[i] = L'\0';
}

}	// namespace stereo
}	// namespace wiz3d

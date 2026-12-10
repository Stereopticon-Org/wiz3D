/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The DX9 wrapper's depth-assist arithmetic that needs no device, shared with the standalone proof in
// TestsPack\Dx9StereoPathTest: the depth map of a pass for each kind of driver projection, the plan and the tap
// coordinates of the GPU reduction to the read-back grid, the displayed part of an eye image, and where an overlay at a
// scene depth goes in each eye. The device side is BaseStereoRenderer_DepthAssist.cpp. See
// docs\stereo_controls_migration_plan.md, "Depth readback".

#pragma once

#include <math.h>

#include "..\Shared\StereoControls.h"
#include "..\Shared\DepthSource.h"
#include "..\Shared\CrosshairPlacement.h"

namespace wiz3d {
namespace stereo {
namespace dx9 {

// ---------------------------------------------------------------------------------------------------------------
// Depth maps. Which projection turned a pass's view depth into stored depth decides the map, and also the unit the
// convergence is in for those draws (StereoControls.h): never mix samples of the two kinds in one loop.

enum DepthMapKind
{
	DepthMapNone      = 0,
	DepthMapSynthetic = 1,	// vertex shaders under the synthetic driver projection: invW in multiples of the game's near plane
	DepthMapGame      = 2,	// the game's own projection (fixed function, or the cached one for shaders): invW in 1 / clip w
};

// The z row of a D3D projection P (row vectors, clip = v * P; P[r * 4 + c] is _(r+1)(c+1)) as depth = m22 + m23 / w,
// w being clip w. With _14 = _24 = _44 = 0, clip w = _34 * view z, and with _13 = _23 = 0 the depth after the divide is
// (_33 * view z + _43) / (_34 * view z) = _33 / _34 + _43 / w, for either handedness (_34 = +1 left-handed, -1
// right-handed) and any scale of _34. False for a projection whose depth or w is not a function of view z alone
// (orthographic, oblique near plane), which has no straight-line map.
inline bool GameDepthRow(const float* P, float& m22, float& m23)
{
	const float m13 = P[2], m23z = P[6], m33 = P[10], m43 = P[14];
	const float m14 = P[3], m24 = P[7], m34 = P[11], m44 = P[15];
	if (!StereoIsFinite(m33) || !StereoIsFinite(m34) || !StereoIsFinite(m43) || m34 == 0.f || m43 == 0.f)
		return false;
	const float tolW = 1e-6f * fabsf(m34);
	if (fabsf(m14) > tolW || fabsf(m24) > tolW || m44 != 0.f)
		return false;
	const float tolZ = 1e-6f * (fabsf(m33) + fabsf(m43));
	if (fabsf(m13) > tolZ || fabsf(m23z) > tolZ)
		return false;
	m22 = m33 / m34;
	m23 = m43;
	return StereoIsFinite(m22);
}

// Stored depth to invW for a pass drawn through the game's projection, with the viewport's MinZ..MaxZ undone.
inline bool GameDepthMap(float m22, float m23, float minZ, float maxZ, DepthMap& out)
{
	DepthMap ofDepth;
	return DepthMapFromZRow(m22, m23, ofDepth) && DepthMapWithDepthRange(ofDepth, minZ, maxZ, out);
}

// Stored depth to invW for a pass of vertex shaders under the synthetic driver projection (syntheticQ its _33): exact
// for any game projection, which the driver never learns (Dx9ShaderOnlyNdcShift).
inline bool SyntheticDepthMap(float syntheticQ, float minZ, float maxZ, DepthMap& out)
{
	if (!StereoIsFinite(syntheticQ) || syntheticQ == 0.f) return false;
	return DepthMapWithDepthRange(Dx9ShaderOnlyDepthMap(syntheticQ), minZ, maxZ, out);
}

// How a vertex-shader draw was made stereo (CBaseStereoRenderer::SetViewStages), which decides the unit of w in the
// x += e * (w - C) it was given, and so which depth map its samples may be read with.
enum ShaderStereoPath
{
	ShaderPathDriverProjection = 0,	// dp4 constants of patch methods 0 and 1, or ModifyVSMatricesWVP: built from the
									// driver projection, synthetic (C in the game's near planes) or the game's (C in clip w)
	ShaderPathOwnClipW         = 1,	// patch method 2: x += e * (w - C) on the shader's own clip w, whatever the driver
									// projection
	ShaderPathOwnProjection    = 2,	// ModifyVSMatricesP: the terms of the shader's own projection constant, C in its clip w
};

// The depth map a stereo depth-writing vertex-shader draw votes for (DepthMapKind), with the z row of a game-projection
// vote in m22, m23 (GameDepthRow). The driver projection is what UpdateProjectionMatrix chose (driverSynthetic, or the
// game's with driverHasRow and its row); ownMatrix is the shader's projection constant for ShaderPathOwnProjection, as
// stored (ownTransposed: the registers hold P transposed). The synthetic map is in multiples of the game's near plane,
// so only draws shifted through the synthetic projection may vote for it; a draw shifted on its own clip w votes for
// the map of the projection that clip w comes from when that is known, else for none.
inline int ShaderDrawDepthKind(int path, bool driverSynthetic, bool driverHasRow, float driverM22, float driverM23,
							   const float* ownMatrix, bool ownTransposed, float& m22, float& m23)
{
	switch (path)
	{
	case ShaderPathDriverProjection:
		if (driverSynthetic)
			return DepthMapSynthetic;
		if (driverHasRow)
		{
			m22 = driverM22;
			m23 = driverM23;
			return DepthMapGame;
		}
		return DepthMapNone;
	case ShaderPathOwnClipW:
		// The shader's clip w is the driver projection's only when that is the game's own (the cached projection the
		// driver path already assumes the shaders use); under the synthetic one the shader's projection is unknown.
		if (!driverSynthetic && driverHasRow)
		{
			m22 = driverM22;
			m23 = driverM23;
			return DepthMapGame;
		}
		return DepthMapNone;
	case ShaderPathOwnProjection:
		{
			if (!ownMatrix)
				return DepthMapNone;
			float P[16];
			for (int r = 0; r < 4; ++r)
				for (int c = 0; c < 4; ++c)
					P[r * 4 + c] = ownTransposed ? ownMatrix[c * 4 + r] : ownMatrix[r * 4 + c];
			return GameDepthRow(P, m22, m23) ? DepthMapGame : DepthMapNone;
		}
	default:
		return DepthMapNone;
	}
}

// ---------------------------------------------------------------------------------------------------------------
// The StretchRect emulation for depth stand-ins (CBaseStereoRenderer::StretchRectDepthSource): a draw writes, as oDepth,
// the depth it samples from the source stand-in (res\DepthGrid.psh, depthCopy and depthCopyRAWZ). INTZ, DF24 and DF16
// return the stored depth in .r already scaled to 0..1, so writing it back stores the same bits. RAWZ returns the raw
// D24S8 bits as bytes, a the high byte of the depth, r the middle, g the low: each byte is recovered exactly from its
// UNORM value, and the 24-bit integer n becomes n / (2^24 - 1) to within half a float step, as n / 2^24 (exact) plus
// its 2^-24 part: a float constant 1 / (2^24 - 1) rounds to 2^-24 or a step above it and would store a neighbour.

const float kTwoToMinus24 = 1.f / 16777216.f;

// What depthCopyRAWZ writes for a texel whose a, r, g read as the given UNORM values (byte / 255), in the shader's order
// of operations.
inline float RawzStoredDepth(float a, float r, float g)
{
	const float hi  = floorf(a * 255.f + 0.5f);
	const float mid = floorf(r * 255.f + 0.5f);
	const float lo  = floorf(g * 255.f + 0.5f);
	const float d = hi * (65536.f * kTwoToMinus24) + mid * (256.f * kTwoToMinus24) + lo * kTwoToMinus24;
	return d + d * kTwoToMinus24;
}

// ---------------------------------------------------------------------------------------------------------------
// The reduction: pixel-shader passes from the left eye's depth to the kDepthGridWidth x kDepthGridHeight grid, each
// output texel the maximum of its taps. The first pass maps stored depth to invW on the way.

const int kDepthGridTapsPerAxis = 4;	// each pass reads 4 x 4 taps per output texel (ps_2_0: 8 interpolators, 2 taps each)
const int kDepthGridTaps        = kDepthGridTapsPerAxis * kDepthGridTapsPerAxis;
const int kDepthGridMaxLevels   = 8;

struct DepthGridLevel
{
	int width;
	int height;
};

// The render targets a srcW x srcH eye is reduced through, the last one the grid; returns how many (0 when the source
// is empty or the plan needs more than maxLevels). Every level is (kDepthGridWidth * m) x (kDepthGridHeight * m) for a
// power of two m, and every step shrinks each axis by at most kDepthGridTapsPerAxis, so a step's footprint is at most
// 4 texels and its taps are at most one texel apart (DepthGridPassCoords). Only the first step's footprints straddle
// source texels; every later level nests exactly in the grid's cells.
inline int PlanDepthGridLevels(int srcW, int srcH, DepthGridLevel* levels, int maxLevels)
{
	if (srcW < 1 || srcH < 1 || maxLevels < 1) return 0;
	int m = 1;
	while (srcW > kDepthGridTapsPerAxis * kDepthGridWidth * m || srcH > kDepthGridTapsPerAxis * kDepthGridHeight * m)
	{
		m *= 2;
		if (m > (1 << 14)) return 0;
	}
	int n = 0;
	for (;;)
	{
		if (n == maxLevels) return 0;
		levels[n].width  = kDepthGridWidth * m;
		levels[n].height = kDepthGridHeight * m;
		++n;
		if (m == 1) break;
		m = m >= kDepthGridTapsPerAxis ? m / kDepthGridTapsPerAxis : 1;
	}
	return n;
}

// The texture coordinates of one pass, per corner of its quad. The quad's corners sit on the target's pixel edges
// (x = -0.5 and outW - 0.5 in D3D9's pixel-centre convention), so each attribute interpolates to its value at the centre
// of every target pixel. Target pixel (ox, oy) covers the source footprint [x0 + ox * fx, x0 + (ox + 1) * fx) with
// fx = w / outW (likewise in y), and its tap (i, j) sits at (i + 0.5) / 4 and (j + 0.5) / 4 across it. Over the whole
// pass the taps form one lattice spaced fx / 4 <= 1 texel apart, starting and ending within half a spacing of the
// region's edges: with point sampling every texel of the region is read by some target pixel, and nothing outside
// the region is (the right eye below the left one in the wide target is never touched).
// coords[corner][tap] is (u, v), corner = cx + 2 * cy, tap = i + 4 * j.
inline void DepthGridPassCoords(float x0, float y0, float w, float h, float texW, float texH, int outW, int outH,
								float coords[4][kDepthGridTaps][2])
{
	const float fx = w / (float)outW;
	const float fy = h / (float)outH;
	for (int corner = 0; corner < 4; ++corner)
	{
		const float px = (corner & 1) ? (float)outW - 0.5f : -0.5f;
		const float py = (corner & 2) ? (float)outH - 0.5f : -0.5f;
		for (int tap = 0; tap < kDepthGridTaps; ++tap)
		{
			const int i = tap % kDepthGridTapsPerAxis;
			const int j = tap / kDepthGridTapsPerAxis;
			coords[corner][tap][0] = (x0 + (px + (i + 0.5f) / kDepthGridTapsPerAxis) * fx) / texW;
			coords[corner][tap][1] = (y0 + (py + (j + 0.5f) / kDepthGridTapsPerAxis) * fy) / texH;
		}
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Where the game's frame is on screen.

// The part of the game's frame the viewer sees, as fractions of it: src (the rectangle display scaling copies out,
// CBaseSwapChain::m_SrcLeft) within full (m_LeftViewRectBeforeScaling). The whole frame when nothing crops.
inline FrameRect DisplayedFrame(long fullLeft, long fullTop, long fullRight, long fullBottom,
								long srcLeft, long srcTop, long srcRight, long srcBottom)
{
	const float w = (float)(fullRight - fullLeft);
	const float h = (float)(fullBottom - fullTop);
	if (!(w > 0.f) || !(h > 0.f) || srcRight <= srcLeft || srcBottom <= srcTop)
		return FullFrame();
	return MakeFrameRect(StereoClampF((srcLeft - fullLeft) / w, 0.f, 1.f), StereoClampF((srcTop - fullTop) / h, 0.f, 1.f),
						 StereoClampF((srcRight - fullLeft) / w, 0.f, 1.f), StereoClampF((srcBottom - fullTop) / h, 0.f, 1.f));
}

// One eye's image in the render target that holds it: the rectangle the displayed part of the game's frame lands in
// (after display scaling; the eye's view rect when nothing scales), and the width the whole game frame has at that
// scale. Disparity is a fraction of that frame width, which is wider than the displayed rectangle when display
// scaling crops the frame.
struct EyeImageGeometry
{
	float dstLeft, dstTop, dstWidth, dstHeight;
	float frameWidth;
};

// dst in target pixels; srcWidth the displayed width in game pixels, gameWidth the game frame's width.
inline EyeImageGeometry MakeEyeImageGeometry(long dstLeft, long dstTop, long dstRight, long dstBottom,
											 long srcWidth, long gameWidth)
{
	EyeImageGeometry g;
	g.dstLeft   = (float)dstLeft;
	g.dstTop    = (float)dstTop;
	g.dstWidth  = (float)(dstRight - dstLeft);
	g.dstHeight = (float)(dstBottom - dstTop);
	g.frameWidth = srcWidth > 0 ? (float)gameWidth * g.dstWidth / (float)srcWidth : g.dstWidth;
	return g;
}

// The centre of an overlay at depth invW in one eye's image (e that eye's clip separation): the aim point (aimX, aimY,
// fractions of the displayed frame, y down) plus the shift the world has at that depth in that eye, with the
// asymmetric safety clamp of ClampedOverlayOffset. invW = 1 / convergence (the screen plane) puts it on the aim point in
// both eyes.
inline void OverlayCentre(const EyeImageGeometry& g, float e, float convergence, float invW, EyeMode mode,
						  float aimX, float aimY, float& x, float& y)
{
	x = g.dstLeft + aimX * g.dstWidth + ClampedOverlayOffset(e, convergence, invW, g.frameWidth, mode);
	y = g.dstTop + aimY * g.dstHeight;
}

}	// namespace dx9
}	// namespace stereo
}	// namespace wiz3d

/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*/

// Where the laser sight goes in each eye's picture (LaserSightVK.cpp). A picture is the rectangle of the image drawn
// into that shows one eye: a whole eye image, or under frame generation (FrameGenVK.cpp Compose) half of the game's
// region of the presented image, each eye squeezed to half its width, or the weave's input made from that pair (each
// half stretched back to the region's width, the right one a swapchain width further on). The sight's centre is the
// picture's centre, the right eye's moved by the disparity the world has at the aim depth in that picture's own pixels,
// and the sight stays inside its picture. Pure math on plain integers, so TestsPack\VkStereoPathTest checks what the
// layer runs.

#pragma once

#include <stdint.h>
#include <math.h>

#include "../Shared/CrosshairPlacement.h"

namespace wiz3d { namespace vk {

struct SightRect { int32_t x, y, w, h; };

// The two pictures of an image holding both eyes, [0] on the left: the halves of `region` (the left one region.w / 2
// wide, as Compose splits it) when squeezed, else `region` and the same rectangle `eyeImageW` further right.
inline void SightPairPictures(const SightRect& region, int32_t eyeImageW, bool squeezed, SightRect out[2])
{
    if (squeezed)
    {
        const int32_t half = region.w / 2;
        out[0] = { region.x, region.y, half, region.h };
        out[1] = { region.x + half, region.y, region.w - half, region.h };
    }
    else
    {
        out[0] = region;
        out[1] = { eyeImageW + region.x, region.y, region.w, region.h };
    }
}

// Whether picture i of the pair (0 the left) shows the right eye: Compose puts it on the right, on the left under
// SwapEyes, and the left eye in both without stereo.
inline bool SightPictureIsRightEye(int i, bool stereoActive, bool swapEyes)
{
    return stereoActive && ((i == 1) != swapEyes);
}

// The sight's centre in a picture: e and c of the frame shown, invW the aim depth (stereo::AimDepthInvW).
inline void SightCentre(const SightRect& pic, bool rightEye, float sep, float conv, float invW, int32_t* cx, int32_t* cy)
{
    const float off = rightEye ? stereo::ClampedOverlayOffset(sep, conv, invW, (float)pic.w, stereo::EyeRightOnly) : 0.f;
    *cx = pic.x + pic.w / 2 + (int32_t)lroundf(off);
    *cy = pic.y + pic.h / 2;
}

}} // namespace wiz3d::vk

/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*/

// The laser sight (gInfo.Input.LaserSightEnable, Ctrl+Num /): a yellow crosshair drawn into each eye's image before
// composition, so every output mode (side by side, top and bottom, interlaced, checkerboard, anaglyph, the weave,
// Katanga, 3D Vision) carries it at one depth. That depth is the aim depth the depth assist smooths
// (AutoFocusVK.cpp, the screen plane until a first sample); each eye's horizontal offset from the image centre is the
// disparity the world has there in that eye (Shared\CrosshairPlacement.h), from the values the presented frame was drawn
// with: 0 for the left eye (the game's camera), e * (1 - c * invW) * W / 2 for the right, clamped wider in front of the
// screen than behind it.
//
// Under DLSS-G frame generation (FrameGenVK.cpp) the eyes are squeezed into one image before DLSS-G, which then
// presents that image and the frames it generates from it. A sight drawn into the eyes before that would be colour
// DLSS-G interpolates along the scene's motion vectors (the layer tags no HUD-less colour or UI for the squeezed pair),
// so it would smear and ghost in generated frames. It is drawn after instead, over every presented image, real and
// generated, into each half (LaserSightDrawPair, placed by LaserSightPlacement.h), with the presented frame's values.
//
// The shape is a few rectangles (four arms around a gap and a centre dot), each filled by a buffer-to-image copy from a
// buffer of opaque yellow texels in the image's own format: no pipeline, any queue, any swapchain format listed in
// FillTexel. Arms are sized in output pixels and scaled by how many eye pixels one output pixel spans.

#include "Layer.h"
#include "ProfileVK.h"
#include "../S3DAPI/GlobalData.h"
#include "../Shared/OutputModeNames.h"
#include "../Shared/CrosshairPlacement.h"
#include "LaserSightPlacement.h"

#include <cstring>

namespace wiz3d { namespace vk {

namespace {

// The look, in output pixels: arms 24 long from the centre with a gap of 4 around it, 3 thick, a 3 x 3 centre dot.
constexpr int kArmLen = 24, kArmHalfThick = 1, kCentreGap = 4, kCentreDot = 1;
// The fill buffer covers the largest rectangle at the largest scale.
constexpr uint32_t kFillTexels = 64 * 64;

// Opaque yellow in the image's format; 0 bytes for a format with no encoding here (no sight drawn).
uint32_t FillTexel(VkFormat f, uint8_t* out)
{
    switch (f)
    {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
    { const uint8_t v[4] = { 255, 255, 0, 255 }; memcpy(out, v, 4); return 4; }
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    { const uint8_t v[4] = { 0, 255, 255, 255 }; memcpy(out, v, 4); return 4; }
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    { const uint32_t v = (3u << 30) | (1023u << 10) | 1023u; memcpy(out, &v, 4); return 4; }
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    { const uint32_t v = (3u << 30) | (1023u << 20) | (1023u << 10); memcpy(out, &v, 4); return 4; }
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    { const uint16_t v[4] = { 0x3c00, 0x3c00, 0, 0x3c00 }; memcpy(out, v, 8); return 8; }
    default:
        return 0;
    }
}

struct Fill { VkFormat format; VkBuffer buf; VkDeviceMemory mem; };

struct LaserSightState
{
    std::vector<Fill> fills;   // never rewritten once made: work in flight reads them
    bool logged = false;
};

std::mutex& StateMu() { static std::mutex m; return m; }
std::unordered_map<DeviceData*, LaserSightState>& States() { static std::unordered_map<DeviceData*, LaserSightState> m; return m; }

VkBuffer FillFor(DeviceData* d, LaserSightState& st, VkFormat format)
{
    for (const Fill& f : st.fills) if (f.format == format) return f.buf;
    uint8_t texel[8];
    const uint32_t bpp = FillTexel(format, texel);
    if (!bpp) return VK_NULL_HANDLE;
    Fill f = { format, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.size = (VkDeviceSize)kFillTexels * bpp;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (d->CreateBuffer(d->device, &bci, nullptr, &f.buf) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, f.buf, &req);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, UINT32_MAX);
    void* p = nullptr;
    if (mai.memoryTypeIndex == UINT32_MAX || d->AllocateMemory(d->device, &mai, nullptr, &f.mem) != VK_SUCCESS ||
        d->BindBufferMemory(d->device, f.buf, f.mem, 0) != VK_SUCCESS || d->MapMemory(d->device, f.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
    {
        d->DestroyBuffer(d->device, f.buf, nullptr);
        if (f.mem) d->FreeMemory(d->device, f.mem, nullptr);
        return VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kFillTexels; ++i) memcpy((uint8_t*)p + (size_t)i * bpp, texel, bpp);
    d->UnmapMemory(d->device, f.mem);
    st.fills.push_back(f);
    return f.buf;
}

// The sight's rectangles around (cx, cy), clipped to its picture, as copy regions.
uint32_t Rects(int32_t cx, int32_t cy, int32_t sx, int32_t sy, const SightRect& clip, VkBufferImageCopy* out)
{
    struct R { int32_t x0, y0, x1, y1; };   // inclusive, output pixels from the centre
    const R shape[5] = {
        { kCentreGap + 1, -kArmHalfThick, kArmLen, kArmHalfThick },      // right arm
        { -kArmLen, -kArmHalfThick, -kCentreGap - 1, kArmHalfThick },    // left arm
        { -kArmHalfThick, kCentreGap + 1, kArmHalfThick, kArmLen },      // lower arm
        { -kArmHalfThick, -kArmLen, kArmHalfThick, -kCentreGap - 1 },    // upper arm
        { -kCentreDot, -kCentreDot, kCentreDot, kCentreDot },            // centre dot
    };
    uint32_t n = 0;
    for (const R& r : shape)
    {
        int32_t x0 = cx + r.x0 * sx, x1 = cx + (r.x1 + 1) * sx, y0 = cy + r.y0 * sy, y1 = cy + (r.y1 + 1) * sy;
        if (x0 < clip.x) x0 = clip.x;
        if (y0 < clip.y) y0 = clip.y;
        if (x1 > clip.x + clip.w) x1 = clip.x + clip.w;
        if (y1 > clip.y + clip.h) y1 = clip.y + clip.h;
        if (x1 <= x0 || y1 <= y0 || (uint32_t)((x1 - x0) * (y1 - y0)) > kFillTexels) continue;
        VkBufferImageCopy& c = out[n++];
        c = {};
        c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        c.imageOffset = { x0, y0, 0 };
        c.imageExtent = { (uint32_t)(x1 - x0), (uint32_t)(y1 - y0), 1 };
    }
    return n;
}

// The fill for the swapchain's format; null, logged once, for a format with no encoding here.
VkBuffer SwapchainFill(DeviceData* d, VkFormat format)
{
    std::lock_guard<std::mutex> g(StateMu());
    LaserSightState& st = States()[d];
    const VkBuffer fill = FillFor(d, st, format);
    if (!fill && !st.logged) { st.logged = true; Log("[laser] swapchain format %d: no laser sight\n", (int)format); }
    return fill;
}

// Each of `n` distinct images from `layout` to TRANSFER_DST_OPTIMAL (toDst), or back.
void Transition(DeviceData* d, VkCommandBuffer cb, const VkImage* images, uint32_t n, VkImageLayout layout, bool toDst)
{
    VkImageMemoryBarrier b[2] = {};
    for (uint32_t i = 0; i < n; ++i)
    {
        b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b[i].srcAccessMask = toDst ? VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        b[i].dstAccessMask = toDst ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
        b[i].oldLayout = toDst ? layout : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b[i].newLayout = toDst ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : layout;
        b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b[i].image = images[i];
        b[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    }
    if (toDst) d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, n, b);
    else d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, n, b);
}

// One eye's sight into `image` (in TRANSFER_DST_OPTIMAL), in picture `pic`.
void DrawSight(DeviceData* d, VkCommandBuffer cb, VkBuffer fill, VkImage image, const SightRect& pic, bool rightEye,
               const StereoValues& v, float invW, int32_t sx, int32_t sy)
{
    int32_t cx, cy;
    SightCentre(pic, rightEye, v.sep, v.conv, invW, &cx, &cy);
    VkBufferImageCopy regions[5];
    const uint32_t n = Rects(cx, cy, sx, sy, pic, regions);
    if (n) d->CmdCopyBufferToImage(cb, fill, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, n, regions);
}

} // namespace

// Side by side squeezes each eye to half the output's width, top and bottom to half its height; the composite
// falls back to half side by side for every mode its compute path does not take.
uint32_t LaserSightScaleX(uint32_t outputMode)
{
    return (outputMode >= (uint32_t)OUTMODE_HALF_TOP_AND_BOTTOM && outputMode <= (uint32_t)OUTMODE_CHECKERBOARD) ? 1u : 2u;
}

uint32_t LaserSightScaleY(uint32_t outputMode)
{
    return (outputMode == (uint32_t)OUTMODE_HALF_TOP_AND_BOTTOM || outputMode == (uint32_t)OUTMODE_FULL_TOP_AND_BOTTOM) ? 2u : 1u;
}

void LaserSightDrawEyes(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage left, VkImage right,
                        VkImageLayout layout, uint32_t scaleX, uint32_t scaleY)
{
    if (!gInfo.Input.LaserSightEnable || !left) return;
    if (right == left) right = VK_NULL_HANDLE;
    const int32_t w = (int32_t)sc.ci.imageExtent.width, h = (int32_t)sc.ci.imageExtent.height;
    if (w <= 0 || h <= 0) return;
    const VkBuffer fill = SwapchainFill(d, sc.ci.imageFormat);
    if (!fill) return;

    // Where the sight sits in each eye: the aim depth's disparity, with the values the presented frame was drawn with.
    const StereoValues v = StereoValuesPresented(d);
    const float invW = AimDepthFor(d, sc);
    const SightRect whole = { 0, 0, w, h };
    const VkImage images[2] = { left, right };
    const uint32_t nImg = right ? 2u : 1u;
    Transition(d, cb, images, nImg, layout, true);
    DrawSight(d, cb, fill, left, whole, false, v, invW, (int32_t)scaleX, (int32_t)scaleY);
    if (right) DrawSight(d, cb, fill, right, whole, true, v, invW, (int32_t)scaleX, (int32_t)scaleY);
    Transition(d, cb, images, nImg, layout, false);
}

void LaserSightDrawPair(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage image, VkImageLayout layout,
                        const VkRect2D& region, bool squeezed)
{
    if (!gInfo.Input.LaserSightEnable || !image || !region.extent.width || !region.extent.height) return;
    const VkBuffer fill = SwapchainFill(d, sc.ci.imageFormat);
    if (!fill) return;

    // A generated frame shows the values of the real frames around it: those of the frame last presented serve.
    const StereoValues v = StereoValuesPresented(d);
    const float invW = AimDepthFor(d, sc);
    SightRect pics[2];
    SightPairPictures({ region.offset.x, region.offset.y, (int32_t)region.extent.width, (int32_t)region.extent.height },
                      (int32_t)sc.ci.imageExtent.width, squeezed, pics);
    const bool stereoActive = gInfo.Input.StereoActive != 0, swapEyes = gInfo.Input.SwapEyes != 0;
    Transition(d, cb, &image, 1, layout, true);
    for (int i = 0; i < 2; ++i)
        DrawSight(d, cb, fill, image, pics[i], SightPictureIsRightEye(i, stereoActive, swapEyes), v, invW, 1, 1);
    Transition(d, cb, &image, 1, layout, false);
}

// After the device is idle.
void LaserSightDestroy(DeviceData* d)
{
    std::lock_guard<std::mutex> g(StateMu());
    auto it = States().find(d);
    if (it == States().end()) return;
    for (const Fill& f : it->second.fills)
    {
        d->DestroyBuffer(d->device, f.buf, nullptr);
        d->FreeMemory(d->device, f.mem, nullptr);
    }
    States().erase(it);
}

}} // namespace wiz3d::vk

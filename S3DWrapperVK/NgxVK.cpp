/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// DLSS-SR, and DLSS-G without Streamline, at the NGX exports: each feature gets a right-eye twin with its own history,
// evaluated on the siblings. The kernels are opaque binary imports, so no replay reaches them (S3DWrapper12/NGX12.cpp).

#include "Layer.h"
#include "../S3DAPI/GlobalData.h"
#include <MinHook.h>

namespace wiz3d { namespace vk {

// Generic 8-slot forwarders: x64 passes everything in registers/stack the same
// way, so forwarding extra UINT64s past the real arity is harmless.
typedef UINT64 (*PFN_Ngx8)(UINT64, UINT64, UINT64, UINT64, UINT64, UINT64, UINT64, UINT64);

// Two routes: the driver's _nvngx.dll and the DLSS snippet (nvngx_dlss.dll exports the whole VULKAN API), which
// Streamline calls directly, so the driver sees no CreateFeature (S3DWrapper12's HookNgxSnippets).
struct NgxRoute
{
    PFN_Ngx8 create = nullptr;     // NVSDK_NGX_VULKAN_CreateFeature(cmdbuf, feature, params, handle*)
    PFN_Ngx8 create1 = nullptr;    // NVSDK_NGX_VULKAN_CreateFeature1(device, cmdbuf, feature, params, handle*)
    PFN_Ngx8 evaluate = nullptr;   // NVSDK_NGX_VULKAN_EvaluateFeature(cmdbuf, handle, params, callback)
    PFN_Ngx8 release = nullptr;    // NVSDK_NGX_VULKAN_ReleaseFeature(handle)
};
static NgxRoute s_route[2];
static thread_local int t_ngxNest = 0;   // a route calling the other: the outer one speaks for both

struct ID3D11Resource;   // pointer-only vtable slots; the d3d headers stay out
struct ID3D12Resource;

// NVSDK_NGX_Parameter, declared exactly as the public nvsdk_ngx_params.h does:
// driver and wrapper both build this with MSVC, so the vtable layouts agree.
struct NgxParameter
{
    virtual void Set(const char*, unsigned long long) = 0;
    virtual void Set(const char*, float) = 0;
    virtual void Set(const char*, double) = 0;
    virtual void Set(const char*, unsigned int) = 0;
    virtual void Set(const char*, int) = 0;
    virtual void Set(const char*, ID3D11Resource*) = 0;
    virtual void Set(const char*, ID3D12Resource*) = 0;
    virtual void Set(const char*, void*) = 0;
    virtual int Get(const char*, unsigned long long*) const = 0;
    virtual int Get(const char*, float*) const = 0;
    virtual int Get(const char*, double*) const = 0;
    virtual int Get(const char*, unsigned int*) const = 0;
    virtual int Get(const char*, int*) const = 0;
    virtual int Get(const char*, ID3D11Resource**) const = 0;
    virtual int Get(const char*, ID3D12Resource**) const = 0;
    virtual int Get(const char*, void**) const = 0;
    virtual void Reset() = 0;
};

// NVSDK_NGX_Resource_VK (nvsdk_ngx_vk.h): what the void* param slots point at.
struct NgxResourceVK
{
    union
    {
        struct { VkImageView view; VkImage image; VkImageSubresourceRange range; VkFormat format; unsigned width, height; } img;
        struct { VkBuffer buffer; unsigned size; } buf;
    } u;
    int  type;        // 0 = image view, 1 = buffer
    bool readWrite;
};

// The DLSS-SR resource slots (nvsdk_ngx_defs.h key strings).
static const int kKeyCount = 7;
static const char* const kResKeys[kKeyCount] = {
    "Color", "Output", "Depth", "MotionVectors",
    "ExposureTexture", "TransparencyMask", "DLSS.Input.Bias.Current.Color.Mask",
};

// DLSS-G's resource slots, its three outputs first.
static const int kFgKeyCount = 10;
static const char* const kFgKeys[kFgKeyCount] = {
    "DLSSG.OutputInterpolated", "DLSSG.OutputReal", "DLSSG.OutputDisableInterpolation", "DLSSG.Backbuffer", "DLSSG.HUDLess",
    "DLSSG.Depth", "DLSSG.MVecs", "DLSSG.UI", "DLSSG.UIAlpha", "DLSSG.BidirectionalDistortionField",
};

// The features that get a right-eye twin: DLSS-SR (1), and DLSS-G (11) unless Streamline runs it (FrameGenVK.cpp).
static bool TwinnedFeature(int id) { return id == 1 ? Vk().VKStereoDLSS : id == 11 && Vk().VKFrameGen && !FgOn(); }

// Left handle -> right twin, and every handle's feature id: all features evaluate through the same export.
static SRWLOCK s_lock = SRWLOCK_INIT;
static void*   s_pairLeft[8];
static void*   s_pairRight[8];
static int     s_pairCount = 0;
static void*   s_featHandle[32];
static int     s_featId[32];
static int     s_featCount = 0;

static void NoteFeature(void* handle, int id)
{
    if (!handle) return;
    AcquireSRWLockExclusive(&s_lock);
    for (int i = 0; i < s_featCount; ++i)
        if (s_featHandle[i] == handle) { s_featId[i] = id; ReleaseSRWLockExclusive(&s_lock); return; }
    if (s_featCount == 32)
    {
        for (int i = 1; i < 32; ++i) { s_featHandle[i - 1] = s_featHandle[i]; s_featId[i - 1] = s_featId[i]; }
        --s_featCount;
    }
    s_featHandle[s_featCount] = handle; s_featId[s_featCount++] = id;
    ReleaseSRWLockExclusive(&s_lock);
}

static void ForgetFeature(void* handle)
{
    if (!handle) return;
    AcquireSRWLockExclusive(&s_lock);
    for (int i = 0; i < s_featCount; ++i)
        if (s_featHandle[i] == handle)
        { s_featHandle[i] = s_featHandle[s_featCount - 1]; s_featId[i] = s_featId[--s_featCount]; break; }
    ReleaseSRWLockExclusive(&s_lock);
}

static int FeatureIdFor(void* handle)
{
    int id = -1;
    AcquireSRWLockShared(&s_lock);
    for (int i = 0; i < s_featCount; ++i) if (s_featHandle[i] == handle) { id = s_featId[i]; break; }
    ReleaseSRWLockShared(&s_lock);
    return id;
}

static void* RightHandleFor(void* left)
{
    void* out = nullptr;
    AcquireSRWLockShared(&s_lock);
    for (int i = 0; i < s_pairCount; ++i) if (s_pairLeft[i] == left) { out = s_pairRight[i]; break; }
    ReleaseSRWLockShared(&s_lock);
    return out;
}

static void* TakePairFor(void* left)
{
    void* out = nullptr;
    AcquireSRWLockExclusive(&s_lock);
    for (int i = 0; i < s_pairCount; ++i)
        if (s_pairLeft[i] == left)
        {
            out = s_pairRight[i];
            s_pairLeft[i] = s_pairLeft[s_pairCount - 1];
            s_pairRight[i] = s_pairRight[--s_pairCount];
            break;
        }
    ReleaseSRWLockExclusive(&s_lock);
    return out;
}

template <int R>
static UINT64 Hooked_Create(UINT64 a0, UINT64 a1, UINT64 a2, UINT64 a3, UINT64 a4, UINT64 a5, UINT64 a6, UINT64 a7)
{
    if (t_ngxNest) return s_route[R].create(a0, a1, a2, a3, a4, a5, a6, a7);
    ++t_ngxNest; ++t_foreignCalls;
    const UINT64 r = s_route[R].create(a0, a1, a2, a3, a4, a5, a6, a7);
    Log("NGX VK CreateFeature (route %d): feature=%d -> 0x%08X handle=%p\n", R, (int)a1, (unsigned)r, a3 ? *(void**)a3 : nullptr);
    if (r == 0x1 && a3 && *(void**)a3) NoteFeature(*(void**)a3, (int)a1);
    if (r == 0x1 && a3 && *(void**)a3 && TwinnedFeature((int)a1))
    {
        // The twin's init work is eye-agnostic; created in the same cb.
        void* rightHandle = nullptr;
        const UINT64 rr = s_route[R].create(a0, a1, a2, (UINT64)&rightHandle, a4, a5, a6, a7);
        if (rr == 0x1 && rightHandle && s_pairCount < 8)
        {
            AcquireSRWLockExclusive(&s_lock);
            s_pairLeft[s_pairCount] = *(void**)a3;
            s_pairRight[s_pairCount++] = rightHandle;
            ReleaseSRWLockExclusive(&s_lock);
            NoteFeature(rightHandle, (int)a1);
        }
        Log("NGX VK right twin -> 0x%08X handle=%p (left %p)\n", (unsigned)rr, rightHandle, *(void**)a3);
    }
    --t_ngxNest; --t_foreignCalls;
    return r;
}

template <int R>
static UINT64 Hooked_Create1(UINT64 a0, UINT64 a1, UINT64 a2, UINT64 a3, UINT64 a4, UINT64 a5, UINT64 a6, UINT64 a7)
{
    if (t_ngxNest) return s_route[R].create1(a0, a1, a2, a3, a4, a5, a6, a7);
    ++t_ngxNest; ++t_foreignCalls;
    const UINT64 r = s_route[R].create1(a0, a1, a2, a3, a4, a5, a6, a7);
    Log("NGX VK CreateFeature1 (route %d): feature=%d -> 0x%08X handle=%p\n", R, (int)a2, (unsigned)r, a4 ? *(void**)a4 : nullptr);
    if (r == 0x1 && a4 && *(void**)a4) NoteFeature(*(void**)a4, (int)a2);
    if (r == 0x1 && a4 && *(void**)a4 && TwinnedFeature((int)a2))
    {
        void* rightHandle = nullptr;
        const UINT64 rr = s_route[R].create1(a0, a1, a2, a3, (UINT64)&rightHandle, a5, a6, a7);
        if (rr == 0x1 && rightHandle && s_pairCount < 8)
        {
            AcquireSRWLockExclusive(&s_lock);
            s_pairLeft[s_pairCount] = *(void**)a4;
            s_pairRight[s_pairCount++] = rightHandle;
            ReleaseSRWLockExclusive(&s_lock);
            NoteFeature(rightHandle, (int)a2);
        }
        Log("NGX VK right twin -> 0x%08X handle=%p (left %p)\n", (unsigned)rr, rightHandle, *(void**)a4);
    }
    --t_ngxNest; --t_foreignCalls;
    return r;
}

struct NgxScope { NgxScope() { ++t_ngxNest; ++t_foreignCalls; } ~NgxScope() { --t_ngxNest; --t_foreignCalls; } };

// 0.4.5 per-eye MV twin for DLSS-SR.
// -----------------------------------------------------------------------------
// The DLSS-SR right-eye feature twin evaluates with the sibling image set
// (color sibling, depth sibling, MV sibling, ...), which carry genuine
// right-eye data: the MV pass is replayed for the right eye like any other.
// A game whose MV image has no sibling (compute-written, not doubled) has
// only the left's MVs, and the right-eye temporal reconstruction would look
// up previous-frame samples at the LEFT eye's pixel positions -- flicker on
// moving objects, worse during camera motion where MV magnitudes are large.
//
// Fix: before right-eye EvaluateFeature, record a CmdCopyImage into a per-
// device scratch that reads the game's MV at pixel (X + shiftPx, Y) and
// writes to pixel (X, Y). Replace the right-eye MotionVectors resource
// with the scratch view. Constant-convergence shift; depth-aware refinement
// is a follow-up (task #133 depth version). Assumes source in
// SHADER_READ_ONLY_OPTIMAL (DLSS's expected input layout); we transition
// it to TRANSFER_SRC_OPTIMAL + back around the copy.
//
// CmdCopyImage preserves format, so a single scratch works across R16G16 /
// R32G32 / R16G16_SNORM variants. We resize + reallocate on format or
// extent change.

static bool EnsureMvTwin(DeviceData* d, uint32_t w, uint32_t h, VkFormat fmt)
{
    if (d->dlssMvTwinImg && d->dlssMvTwinFmt == fmt && d->dlssMvTwinW == w && d->dlssMvTwinH == h) return true;
    if (d->dlssMvTwinView) { d->DestroyImageView(d->device, d->dlssMvTwinView, nullptr); d->dlssMvTwinView = VK_NULL_HANDLE; }
    if (d->dlssMvTwinImg)  { d->DestroyImage(d->device, d->dlssMvTwinImg, nullptr);       d->dlssMvTwinImg  = VK_NULL_HANDLE; }
    if (d->dlssMvTwinMem)  { d->FreeMemory(d->device, d->dlssMvTwinMem, nullptr);         d->dlssMvTwinMem  = VK_NULL_HANDLE; }
    d->dlssMvTwinFmt = VK_FORMAT_UNDEFINED; d->dlssMvTwinW = 0; d->dlssMvTwinH = 0;

    VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = { w, h, 1 };
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (d->CreateImage(d->device, &ci, nullptr, &d->dlssMvTwinImg) != VK_SUCCESS) return false;

    VkMemoryRequirements req = {};
    d->GetImageMemoryRequirements(d->device, d->dlssMvTwinImg, &req);
    VkPhysicalDeviceMemoryProperties mp = {};
    d->inst->GetPhysicalDeviceMemoryProperties(d->physDev, &mp);
    uint32_t typeIdx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            { typeIdx = i; break; }
    if (typeIdx == UINT32_MAX) return false;
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = typeIdx;
    if (d->AllocateMemory(d->device, &mai, nullptr, &d->dlssMvTwinMem) != VK_SUCCESS) return false;
    if (d->BindImageMemory(d->device, d->dlssMvTwinImg, d->dlssMvTwinMem, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vci.image = d->dlssMvTwinImg;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (d->CreateImageView(d->device, &vci, nullptr, &d->dlssMvTwinView) != VK_SUCCESS) return false;

    d->dlssMvTwinFmt = fmt; d->dlssMvTwinW = w; d->dlssMvTwinH = h;
    return true;
}

// Record barriers + CmdCopyImage into cb. src must be a game-owned 2D single-
// mip MV image currently in SHADER_READ_ONLY_OPTIMAL (DLSS evaluate's input
// expectation). shiftPx can be signed: positive means the right eye samples
// LEFT pixels at (X+shiftPx, Y). Returns true if scratch is populated and
// ready; false means the twin wasn't produced (format unsupported, extent
// invalid, shift 0) and the caller should fall back to the sibling.
static bool RecordMvTwinCopy(DeviceData* d, VkCommandBuffer cb, VkImage src, VkFormat srcFmt,
                             uint32_t w, uint32_t h, int shiftPx)
{
    if (!w || !h || shiftPx == 0) return false;
    // DLSS can take MVs in a range of 2- and 4-component formats. CmdCopyImage
    // is a byte-level copy for format-identical src/dst, so we just need to
    // allow the formats the industry uses here. For 4-component formats the
    // BA channels (jitter / confidence / UV-offset in some engines) shift
    // alongside RG -- benign because they're not temporally-sampled.
    // Unknown format -> fall through to the mono sibling path AND log a
    // one-time warning so we learn which format to add next.
    switch (srcFmt)
    {
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:          // UE5 velocity texture (RG=MV, BA=jitter)
    case VK_FORMAT_R32G32B32A32_SFLOAT:          // custom engines, high precision
    case VK_FORMAT_R8G8_SNORM:                   // mobile / Switch-era precision
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:           // less common but valid
    case VK_FORMAT_R8G8B8A8_SNORM:
        break;
    default:
    {
        static std::atomic<uint32_t> s_seenFmtMask{ 0 };
        const uint32_t bit = (uint32_t)srcFmt & 63u;
        const uint32_t mask = 1u << bit;
        if (!(s_seenFmtMask.fetch_or(mask, std::memory_order_relaxed) & mask))
            Log("[mv-twin] unsupported MV format %d, falling through to mono sibling -- "
                "add it to NgxVK.cpp's RecordMvTwinCopy whitelist\n", (int)srcFmt);
        return false;
    }
    }
    if (!EnsureMvTwin(d, w, h, srcFmt)) return false;

    const int absShift = shiftPx < 0 ? -shiftPx : shiftPx;
    if ((uint32_t)absShift >= w) return false;    // shift wider than image: nothing sensible to copy
    const uint32_t copyW = w - (uint32_t)absShift;

    // Four barriers: src SHADER_READ_ONLY -> TRANSFER_SRC, twin UNDEFINED/OLD -> TRANSFER_DST.
    VkImageMemoryBarrier pre[2] = {};
    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre[0].srcQueueFamilyIndex = pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].image = src;
    pre[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    pre[1] = pre[0];
    pre[1].srcAccessMask = 0;
    pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre[1].image = d->dlssMvTwinImg;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

    // Clear the strip that won't be covered by the shifted copy to zero (no motion).
    const VkClearColorValue zero = {};
    VkImageSubresourceRange all = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    d->CmdClearColorImage(cb, d->dlssMvTwinImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);

    // Shifted copy. For positive shiftPx: dst[0..copyW] = src[shiftPx..w].
    //          for negative shiftPx: dst[-shiftPx..w] = src[0..copyW].
    VkImageCopy region = {};
    region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.dstSubresource = region.srcSubresource;
    region.srcOffset = { shiftPx > 0 ? shiftPx : 0, 0, 0 };
    region.dstOffset = { shiftPx > 0 ? 0 : -shiftPx, 0, 0 };
    region.extent = { copyW, h, 1 };
    d->CmdCopyImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    d->dlssMvTwinImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    // Transition: src back to SHADER_READ_ONLY_OPTIMAL (DLSS evaluate expects
    // it there), twin -> SHADER_READ_ONLY_OPTIMAL for the DLSS read.
    VkImageMemoryBarrier post[2] = {};
    post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post[0].srcQueueFamilyIndex = post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[0].image = src;
    post[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    post[1] = post[0];
    post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post[1].image = d->dlssMvTwinImg;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 0, nullptr, 0, nullptr, 2, post);
    ++d->statMvTwinDispatched;
    return true;
}

void NgxMvTwinDestroy(DeviceData* d)
{
    if (!d) return;
    if (d->dlssMvTwinView) { d->DestroyImageView(d->device, d->dlssMvTwinView, nullptr); d->dlssMvTwinView = VK_NULL_HANDLE; }
    if (d->dlssMvTwinImg)  { d->DestroyImage(d->device, d->dlssMvTwinImg, nullptr);       d->dlssMvTwinImg  = VK_NULL_HANDLE; }
    if (d->dlssMvTwinMem)  { d->FreeMemory(d->device, d->dlssMvTwinMem, nullptr);         d->dlssMvTwinMem  = VK_NULL_HANDLE; }
    d->dlssMvTwinFmt = VK_FORMAT_UNDEFINED; d->dlssMvTwinW = 0; d->dlssMvTwinH = 0;
}

// The right eye's generated frame, from the siblings of everything DLSS-G was given. An output without one is left out of
// the call, or it would overwrite the left eye's; an input without one (the UI) is the same in both eyes.
template <int R>
static void EvaluateRightFrame(DeviceData* d, UINT64 cb, void* rightHandle, UINT64 params, UINT64 callback)
{
    auto* p = (NgxParameter*)params;
    NgxResourceVK right[kFgKeyCount];
    void* left[kFgKeyCount] = {};
    unsigned given = 0, doubled = 0;   // a bit per slot
    {
        std::lock_guard<std::shared_mutex> g(d->lock);
        for (int i = 0; i < kFgKeyCount; ++i)
        {
            if (p->Get(kFgKeys[i], &left[i]) != 0x1 || !left[i]) { left[i] = nullptr; continue; }
            given |= 1u << i;
            right[i] = *(const NgxResourceVK*)left[i];
            auto& img = right[i].u.img;
            if (right[i].type == 0 && ImageIsStereo(d, img.image, &img.image) && ViewSibling(d, img.view, &img.view)) doubled |= 1u << i;
        }
    }
    UINT64 rr = 0;
    if (doubled & 1)
    {
        for (int i = 0; i < kFgKeyCount; ++i)
            if (doubled >> i & 1) p->Set(kFgKeys[i], (void*)&right[i]);
            else if (left[i] && i < 3) p->Set(kFgKeys[i], (void*)nullptr);
        rr = s_route[R].evaluate(cb, (UINT64)rightHandle, params, callback, 0, 0, 0, 0);
        for (int i = 0; i < kFgKeyCount; ++i) if (left[i]) p->Set(kFgKeys[i], left[i]);
    }
    static std::atomic<unsigned> s_n{ 0 };
    const unsigned n = ++s_n;
    if (n <= 3 || n % 2000 == 0 || (rr != 0x1 && n < 20))
        Log("NGX VK right generated frame #%u -> 0x%08X (slots given 0x%X, with a sibling 0x%X)\n", n, (unsigned)rr, given, doubled);
}

template <int R>
static UINT64 Hooked_Evaluate(UINT64 a0, UINT64 a1, UINT64 a2, UINT64 a3, UINT64 a4, UINT64 a5, UINT64 a6, UINT64 a7)
{
    if (t_ngxNest) return s_route[R].evaluate(a0, a1, a2, a3, a4, a5, a6, a7);
    NgxScope scope;
    const int fid = FeatureIdFor((void*)a1);
    const UINT64 r = s_route[R].evaluate(a0, a1, a2, a3, a4, a5, a6, a7);
    void* rightHandle = RightHandleFor((void*)a1);
    if (!rightHandle || r != 0x1) return r;
    DeviceData* d = FindDevice((const void*)a0);
    if (!d || !d->stereoEnabled) return r;
    if (fid == 11) { EvaluateRightFrame<R>(d, a0, rightHandle, a2, a3); return r; }

    // Re-aim every param that has a sibling; the Output must have one or the
    // right evaluate would stomp the left eye's upscale.
    auto* p = (NgxParameter*)a2;
    static NgxResourceVK s_right[kKeyCount];   // driver reads them during the call
    void* leftPtr[kKeyCount] = {};
    bool  present[kKeyCount] = {};
    bool  outputOk = false;
    {
        std::lock_guard<std::shared_mutex> g(d->lock);
        for (int i = 0; i < kKeyCount; ++i)
        {
            void* v = nullptr;
            if (!p || p->Get(kResKeys[i], &v) != 0x1 || !v) continue;
            auto* res = (NgxResourceVK*)v;
            if (res->type != 0) continue;                      // image views only

            // 0.4.5 MotionVectors per-eye twin, where the game's MV image is not doubled (RecordMvTwinCopy). A doubled one
            // holds the vectors the right eye's own replay drew.
            VkImage mvSibling = VK_NULL_HANDLE;
            if (i == 3 && Vk().VKStereoDLSSMvTwin && d->stereoEnabled && !ImageIsStereo(d, res->u.img.image, &mvSibling))
            {
                const uint32_t mvW = res->u.img.width;
                const uint32_t mvH = res->u.img.height;
                // The right eye's picture sits lastSep * width / 2 to the right of the left's: its pixel X is the left's X - shift.
                const int shiftPx = -(int)(d->lastSep * (float)mvW * 0.5f);
                if (mvW && mvH && RecordMvTwinCopy(d, (VkCommandBuffer)a0, res->u.img.image,
                                                   res->u.img.format, mvW, mvH, shiftPx))
                {
                    s_right[i] = *res;
                    s_right[i].u.img.image = d->dlssMvTwinImg;
                    s_right[i].u.img.view = d->dlssMvTwinView;
                    leftPtr[i] = v;
                    present[i] = true;
                    continue;
                }
                // Twin failed (unsupported format, shift 0, ...) -- fall
                // through to sibling path. Yields the previous flicker,
                // but no worse than before this fix.
            }

            VkImage sibImg = VK_NULL_HANDLE;
            VkImageView sibView = VK_NULL_HANDLE;
            if (!ImageIsStereo(d, res->u.img.image, &sibImg)) continue;
            if (!ViewSibling(d, res->u.img.view, &sibView)) continue;
            s_right[i] = *res;
            s_right[i].u.img.image = sibImg;
            s_right[i].u.img.view = sibView;
            leftPtr[i] = v;
            present[i] = true;
            if (i == 1) outputOk = true;
        }
    }
    static volatile LONG s_n = 0;
    const LONG n = InterlockedIncrement(&s_n);
    if (!outputOk)
    {
        if (n <= 3 || n % 2000 == 0) Log("NGX VK evaluate #%ld: no Output sibling, right eye skipped\n", n);
        return r;
    }
    for (int i = 0; i < kKeyCount; ++i) if (present[i]) p->Set(kResKeys[i], (void*)&s_right[i]);
    const UINT64 rr = s_route[R].evaluate(a0, (UINT64)rightHandle, a2, a3, a4, a5, a6, a7);
    for (int i = 0; i < kKeyCount; ++i) if (present[i]) p->Set(kResKeys[i], leftPtr[i]);
    if (n <= 3 || n % 2000 == 0 || rr != 0x1)
        Log("NGX VK right evaluate #%ld -> 0x%08X (in %d/%d sibling'd)\n", n, (unsigned)rr,
            (int)(present[0] + present[2] + present[3]), 3);
    return r;
}

template <int R>
static UINT64 Hooked_Release(UINT64 a0, UINT64 a1, UINT64 a2, UINT64 a3, UINT64 a4, UINT64 a5, UINT64 a6, UINT64 a7)
{
    if (t_ngxNest) return s_route[R].release(a0, a1, a2, a3, a4, a5, a6, a7);
    NgxScope scope;
    void* rightHandle = TakePairFor((void*)a0);
    ForgetFeature((void*)a0);
    if (rightHandle) ForgetFeature(rightHandle);
    const UINT64 r = s_route[R].release(a0, a1, a2, a3, a4, a5, a6, a7);
    if (rightHandle) s_route[R].release((UINT64)rightHandle, a1, a2, a3, a4, a5, a6, a7);
    return r;
}

static bool HookExport(HMODULE m, const char* name, void* detour, PFN_Ngx8* orig)
{
    void* target = (void*)GetProcAddress(m, name);
    if (!target) { Log("  NGX VK %s: not exported\n", name); return false; }
    if (MH_CreateHook(target, detour, (void**)orig) != MH_OK || MH_EnableHook(target) != MH_OK)
    { Log("  NGX VK %s: hook failed\n", name); return false; }
    Log("  NGX VK %s @ %p\n", name, target);
    return true;
}

template <int R>
static void HookRoute(HMODULE m)
{
    wchar_t path[MAX_PATH] = L"?";
    GetModuleFileNameW(m, path, MAX_PATH);
    Log("NGX VK watcher: module loaded, hooking route %d (%ls)\n", R, path);
    if (MH_Initialize() != MH_OK && MH_Initialize() != MH_ERROR_ALREADY_INITIALIZED)
        Log("NGX VK watcher: MH_Initialize failed (continuing)\n");
    HookExport(m, "NVSDK_NGX_VULKAN_CreateFeature",   (void*)Hooked_Create<R>,   &s_route[R].create);
    HookExport(m, "NVSDK_NGX_VULKAN_CreateFeature1",  (void*)Hooked_Create1<R>,  &s_route[R].create1);
    HookExport(m, "NVSDK_NGX_VULKAN_EvaluateFeature", (void*)Hooked_Evaluate<R>, &s_route[R].evaluate);
    HookExport(m, "NVSDK_NGX_VULKAN_ReleaseFeature",  (void*)Hooked_Release<R>,  &s_route[R].release);
}

static DWORD WINAPI NgxWatchThread(void*)
{
    bool core = false, snippet = false;
    for (int i = 0; i < 2400 && !(core && snippet); ++i)
    {
        if (!core)
        {
            HMODULE m = GetModuleHandleW(L"_nvngx.dll");
            if (!m) m = GetModuleHandleW(L"nvngx.dll");
            if (m) { HookRoute<0>(m); core = true; }
        }
        if (!snippet)
        {
            HMODULE m = GetModuleHandleW(L"nvngx_dlss.dll");
            if (m) { HookRoute<1>(m); snippet = true; }
        }
        Sleep(core && snippet ? 0 : 250);
    }
    if (!core && !snippet) Log("NGX VK watcher: no nvngx module after the wait (DLSS off or not NVIDIA)\n");
    return 0;
}

void InstallNgxWatcherVK()
{
    if (!Vk().VKStereoDLSS && !Vk().VKFrameGen) return;
    static volatile LONG s_once = 0;
    if (InterlockedCompareExchange(&s_once, 1, 0) != 0) return;
    HANDLE t = CreateThread(nullptr, 0, NgxWatchThread, nullptr, 0, nullptr);
    if (t) CloseHandle(t); else Log("NGX VK watcher: thread creation failed\n");
}

}} // namespace wiz3d::vk

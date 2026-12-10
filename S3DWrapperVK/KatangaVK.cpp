/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*/

// Katanga output on the Vulkan layer.
//
// Katanga is bo3b's open-source stereo-content viewer. Protocol summary:
//   - Named shared memory "Local\\KatangaMappedFile" holds a 32-bit HANDLE
//     (PtrToUint of our shared texture's KMT handle).
//   - Named mutex "KatangaSetupMutex" is Katanga-owned; we open with
//     SYNCHRONIZE only. Katanga MUST be running first; if the mutex doesn't
//     exist, we fall back to Half-SBS on screen.
//   - Texture: 2W x H, R8G8B8A8_UNORM, D3D11_RESOURCE_MISC_SHARED (legacy
//     KMT, NOT _NTHANDLE).
//   - Sync: pure setup-mutex handshake, no keyed mutex. Each frame: wait
//     the mutex, write both eyes into the shared tex halves, release.
//
// Vulkan-side implementation:
//   - Export a VkImage + VkDeviceMemory using
//     VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT. The handle we
//     publish to Katanga is the vkGetMemoryWin32HandleKHR result for that
//     memory, PtrToUint'd into the mapped file.
//   - Per frame we copy left eye to [0..W), right eye to [W..2W) via the
//     swapchain's own cb, submit, and WAIT for the fence before releasing
//     Katanga's mutex (otherwise Katanga reads stale/partial pixels).
//     The CPU stall is intrinsic to Katanga's pure-mutex protocol -- a
//     later follow-up could pipeline this with a 1-frame delay.
//
// License: KatangaProducer.h and Shared/KatangaProducer.cpp document that
// the protocol is an API contract (not copyrightable). Nothing from
// Katanga's GPL-3 source is linked, embedded, or depended on at build or
// run time.

#include "Layer.h"
#include "ProfileVK.h"
#include "../S3DAPI/GlobalData.h"
#include "../Shared/OutputModeNames.h"

#include <cstring>

namespace wiz3d { namespace vk {

namespace {

constexpr const wchar_t* kKatangaSetupMutex = L"KatangaSetupMutex";
constexpr const wchar_t* kKatangaMappedFile = L"Local\\KatangaMappedFile";
constexpr DWORD          kMutexWaitMs       = 1000;   // 1s cap; tears a frame but avoids a hang

struct KatangaState
{
    bool            tried    = false;
    bool            ready    = false;
    bool            failed   = false;    // permanent capability gap (extension missing)
    bool            loggedWaitingForKatanga = false;  // 0.5.1 log-once for "mutex not found" retries

    // Katanga-owned handshake.
    HANDLE          setupMutex = nullptr;
    HANDLE          mappedFile = nullptr;
    void*           mappedView = nullptr;

    // Vulkan-owned exported SBS image. 2W x H, format matches the swapchain
    // (strip _SRGB like Katanga's DX11 side).
    uint32_t        sbsW = 0, sbsH = 0;
    VkFormat        sbsFormat = VK_FORMAT_UNDEFINED;
    VkImage         sbsImg = VK_NULL_HANDLE;
    VkDeviceMemory  sbsMem = VK_NULL_HANDLE;
    HANDLE          sbsKmt = nullptr;      // KMT shared handle published to Katanga
    bool            sbsLayoutKnown = false;
};

KatangaState& State()
{
    static KatangaState s;
    return s;
}

uint32_t FindMemoryType(DeviceData* d, uint32_t typeBits, VkMemoryPropertyFlags props)
{
    VkPhysicalDeviceMemoryProperties mp = {};
    d->inst->GetPhysicalDeviceMemoryProperties(d->physDev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    return UINT32_MAX;
}

VkFormat StripSrgb(VkFormat f)
{
    switch (f)
    {
    case VK_FORMAT_R8G8B8A8_SRGB:  return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:  return VK_FORMAT_B8G8R8A8_UNORM;
    default:                       return f;
    }
}

VkImageMemoryBarrier Barrier(VkImage img, VkImageLayout from, VkImageLayout to,
                             VkAccessFlags srcA, VkAccessFlags dstA)
{
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    return b;
}

bool EnsureReady(DeviceData* d, uint32_t gameW, uint32_t gameH, VkFormat scFormat)
{
    KatangaState& s = State();
    // s.failed is sticky only for permanent capability gaps (missing extension).
    // "Katanga not running yet" is retriable on the next call.
    if (s.failed) return false;
    if (s.ready && s.sbsW == gameW * 2u && s.sbsH == gameH && s.sbsFormat == StripSrgb(scFormat)) return true;

    if (!d->externalMemoryWin32 || !d->GetMemoryWin32HandleKHR)
    {
        if (!s.failed)   // log once
            Log("Katanga: VK_KHR_external_memory_win32 not available -- Katanga output unavailable\n");
        s.failed = true;    // permanent, driver/device capability gap
        return false;
    }

    // Katanga must be running first: open its setup mutex SYNCHRONIZE-only.
    // 0.5.1: no s.failed on missing mutex -- probe again next frame so
    // launching Katanga after the game recovers without a restart. s.tried
    // only pins across a single frame if we got past the mutex (it gates
    // the heavier image+export work past this point).
    s.setupMutex = OpenMutexW(SYNCHRONIZE, FALSE, kKatangaSetupMutex);
    if (!s.setupMutex)
    {
        if (!s.loggedWaitingForKatanga)
        {
            Log("Katanga: setup mutex not found (Katanga not running?) -- will retry each frame\n");
            s.loggedWaitingForKatanga = true;   // don't log every frame
        }
        return false;
    }
    s.loggedWaitingForKatanga = false;   // Katanga came up; re-arm the log-once marker in case it goes away again
    s.tried = true;

    s.mappedFile = OpenFileMappingW(FILE_MAP_WRITE, FALSE, kKatangaMappedFile);
    if (!s.mappedFile)
    {
        Log("Katanga: mapped file open failed (GLE=%lu) -- Katanga output unavailable\n", GetLastError());
        CloseHandle(s.setupMutex); s.setupMutex = nullptr;
        s.tried = false;
        return false;
    }
    s.mappedView = MapViewOfFile(s.mappedFile, FILE_MAP_WRITE, 0, 0, sizeof(UINT32));
    if (!s.mappedView)
    {
        Log("Katanga: MapViewOfFile failed (GLE=%lu)\n", GetLastError());
        CloseHandle(s.mappedFile); s.mappedFile = nullptr;
        CloseHandle(s.setupMutex); s.setupMutex = nullptr;
        s.tried = false;
        return false;
    }

    // Create exported VkImage: 2W x H, matched to the swapchain format (strip sRGB).
    const uint32_t sbsW = gameW * 2u;
    const uint32_t sbsH = gameH;
    const VkFormat fmt  = StripSrgb(scFormat);

    VkExternalMemoryImageCreateInfo emi = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ici.pNext = &emi;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = { sbsW, sbsH, 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (d->CreateImage(d->device, &ici, nullptr, &s.sbsImg) != VK_SUCCESS)
    {
        Log("Katanga: CreateImage (exported SBS) failed\n");
        s.failed = true;
        return false;
    }

    VkMemoryRequirements req = {};
    d->GetImageMemoryRequirements(d->device, s.sbsImg, &req);

    // Export-enabled allocation. Dedicated required because of external-memory rules.
    VkExportMemoryAllocateInfo exp = { VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    VkMemoryDedicatedAllocateInfo ded = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
    ded.image = s.sbsImg;
    ded.pNext = &exp;
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.pNext = &ded;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX ||
        d->AllocateMemory(d->device, &mai, nullptr, &s.sbsMem) != VK_SUCCESS)
    {
        Log("Katanga: exported memory AllocateMemory failed\n");
        s.failed = true;
        return false;
    }
    if (d->BindImageMemory(d->device, s.sbsImg, s.sbsMem, 0) != VK_SUCCESS)
    {
        Log("Katanga: BindImageMemory (exported SBS) failed\n");
        s.failed = true;
        return false;
    }

    // Query the KMT handle for Katanga to open on its D3D11 side.
    VkMemoryGetWin32HandleInfoKHR ghi = { VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR };
    ghi.memory = s.sbsMem;
    ghi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_KMT_BIT;
    if (d->GetMemoryWin32HandleKHR(d->device, &ghi, &s.sbsKmt) != VK_SUCCESS || !s.sbsKmt)
    {
        Log("Katanga: GetMemoryWin32HandleKHR (KMT) failed\n");
        s.failed = true;
        return false;
    }

    // Publish the KMT handle through the mapped file. PtrToUint is the exact
    // protocol -- see KatangaProducer.h protocol doc + Deviare DX11 reference.
    const UINT32 publish = (UINT32)(uintptr_t)s.sbsKmt;
    memcpy(s.mappedView, &publish, sizeof(publish));

    s.sbsW = sbsW;
    s.sbsH = sbsH;
    s.sbsFormat = fmt;
    s.ready = true;
    // Telemetry: wrapper, bb_fmt, stripped fmt, SBS dims, swap state, eye convention, published handle.
    // Helps separate per-consumer symptom reports (Katanga.exe vs VRScreenCap vs WibbleWobble vs StereoShutter).
    Log("Katanga[VK]: ready bb_fmt=%d stripped_fmt=%d sbs=%ux%u swap_eyes=%d convention=%s kmt=0x%08X\n",
        (int)scFormat, (int)fmt, sbsW, sbsH,
        gInfo.Input.SwapEyes ? 1 : 0,
        gInfo.Input.SwapEyes ? "parallel" : "bo3b-cross-eyed",
        publish);
    return true;
}

} // namespace

bool KatangaSelected()
{
    return gInfo.OutputMode == (DWORD)OUTMODE_KATANGA;
}

bool KatangaFrame(DeviceData* d, SwapchainInfo& sc, VkQueue queue, uint32_t idx,
                  VkImage left, VkImage right, uint32_t w, uint32_t h,
                  VkSemaphore* outDone)
{
    if (!d || !left || !right || !w || !h || !outDone) return false;
    if (!EnsureReady(d, w, h, sc.ci.imageFormat)) return false;

    KatangaState& s = State();

    // bo3b's Katanga protocol is cross-eyed: right-eye lands in the left
    // half of the shared image, left-eye in the right half. See
    // InProc_DX11.cpp lines 294-300 and the top-of-file comment "we need
    // to swap eyes for Unity". lsrc/rsrc name the SBS *halves* we're
    // writing into, not the source eyes, so lsrc feeds x=0 and rsrc
    // feeds x=w. SwapEyes=1 reverts to parallel SBS for consumers
    // (VRScreenCap et al.) that expect left-on-left.
    VkImage lsrc = gInfo.Input.StereoActive ? right : left;  // left half gets right eye
    VkImage rsrc = left;                                      // right half gets left eye
    if (gInfo.Input.SwapEyes && gInfo.Input.StereoActive) { VkImage t = lsrc; lsrc = rsrc; rsrc = t; }

    // Wait for Katanga to let us overwrite its shared texture.
    DWORD wait = WaitForSingleObject(s.setupMutex, kMutexWaitMs);
    if (wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED)
    {
        static bool s_once = false;
        if (!s_once) { s_once = true; Log("Katanga: setup mutex wait timeout (%lu) -- falling back to Half-SBS this frame\n", wait); }
        return false;
    }

    d->WaitForFences(d->device, 1, &sc.fences[idx], VK_TRUE, UINT64_MAX);
    d->ResetFences(d->device, 1, &sc.fences[idx]);

    VkCommandBuffer cb = sc.cmds[idx];
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (d->BeginCommandBuffer(cb, &bi) != VK_SUCCESS)
    {
        ReleaseMutex(s.setupMutex);
        return false;
    }

    VkImageMemoryBarrier pre[3] = {
        Barrier(lsrc, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
        Barrier(rsrc, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
        Barrier(s.sbsImg, s.sbsLayoutKnown ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT),
    };
    uint32_t preCount = (lsrc == rsrc) ? 2u : 3u;
    if (preCount == 2u) pre[1] = pre[2];
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, nullptr, 0, nullptr, preCount, pre);
    // The laser sight into each eye (by eye, not by the halves they go to) before the copies.
    LaserSightDrawEyes(d, sc, cb, left, gInfo.Input.StereoActive ? right : VK_NULL_HANDLE, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 1);

    VkImageCopy copyL = {};
    copyL.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copyL.dstSubresource = copyL.srcSubresource;
    copyL.srcOffset = { 0, 0, 0 };
    copyL.dstOffset = { 0, 0, 0 };
    copyL.extent    = { w, h, 1 };
    d->CmdCopyImage(cb, lsrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    s.sbsImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyL);

    VkImageCopy copyR = copyL;
    copyR.dstOffset = { (int32_t)w, 0, 0 };
    d->CmdCopyImage(cb, rsrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    s.sbsImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyR);
    s.sbsLayoutKnown = true;

    // Put img back to PRESENT_SRC_KHR for QueuePresent (monitor shows the left eye).
    VkImageMemoryBarrier post = Barrier(lsrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT);
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &post);

    if (d->EndCommandBuffer(cb) != VK_SUCCESS)
    {
        ReleaseMutex(s.setupMutex);
        return false;
    }

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &sc.done[idx];
    VkResult vr = d->QueueSubmit(queue, 1, &si, sc.fences[idx]);
    if (vr != VK_SUCCESS)
    {
        Log("Katanga: QueueSubmit failed %d\n", vr);
        ReleaseMutex(s.setupMutex);
        return false;
    }

    // Wait for the copy to complete before releasing the mutex: Katanga's D3D11
    // side opens the shared texture and reads immediately after the ReleaseMutex,
    // so the pixels must already be there. Pure-mutex protocol has no better
    // option than a CPU stall; the 1s fence timeout caps a GPU hang.
    d->WaitForFences(d->device, 1, &sc.fences[idx], VK_TRUE, 1'000'000'000ull);
    ReleaseMutex(s.setupMutex);

    *outDone = sc.done[idx];
    return true;
}

void KatangaShutdown(DeviceData* d)
{
    KatangaState& s = State();
    if (!s.tried) return;
    if (d && d->DeviceWaitIdle) d->DeviceWaitIdle(d->device);

    // Null the mapped view (publish HANDLE == 0) before releasing the texture
    // so Katanga stops opening a dead handle.
    if (s.mappedView)
    {
        const UINT32 zero = 0;
        memcpy(s.mappedView, &zero, sizeof(zero));
        UnmapViewOfFile(s.mappedView);
        s.mappedView = nullptr;
    }
    if (s.mappedFile) { CloseHandle(s.mappedFile); s.mappedFile = nullptr; }
    if (s.setupMutex) { CloseHandle(s.setupMutex); s.setupMutex = nullptr; }

    if (d && s.sbsImg && d->DestroyImage) { d->DestroyImage(d->device, s.sbsImg, nullptr); s.sbsImg = VK_NULL_HANDLE; }
    if (d && s.sbsMem && d->FreeMemory)   { d->FreeMemory(d->device, s.sbsMem, nullptr);   s.sbsMem = VK_NULL_HANDLE; }
    // KMT handles are kernel-owned refs on the underlying allocation; closing them
    // here is correct per VK_KHR_external_memory_win32 (callee takes ownership).
    if (s.sbsKmt) { CloseHandle(s.sbsKmt); s.sbsKmt = nullptr; }

    s = KatangaState{};
}

}} // namespace wiz3d::vk

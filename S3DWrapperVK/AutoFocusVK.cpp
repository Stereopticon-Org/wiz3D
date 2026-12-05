/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*/

// AutoFocus on the Vulkan layer. Mirrors S3DWrapper10/ShiftFinder11 +
// S3DAPI/ImageProcessing's ShiftFinder base: one object per swapchain,
// runs an image-correlation worker over left+right eye content to find
// the pixel disparity at the screen-centre ROI, feeds UpdateZPS back
// into gInfo.Input.GetActivePreset()->One_div_ZPS.
//
// The base class owns the worker thread + the SSE correlator; we only
// supply GetRTData() -- the Vulkan-specific readback of eye content into
// the base's mono CPU buffers.
//
// Readback pipeline:
//   - N staging VkBuffers (HOST_VISIBLE | HOST_COHERENT), one per
//     swapchain image, persistently mapped.
//   - RecordCopy(cb, leftImg, rightImg, idx) appends a CmdCopyImageToBuffer
//     for the per-eye ROI into stagingBuf[idx] inside the main composite cb.
//     By the time this cb is submitted and sc.fences[idx] is waited on next
//     time image idx is presented, the previous frame's data is safe to
//     read from mapped[idx] without any extra fence of our own.
//   - FindShift(idx) is called AFTER RecordCopy; the base synchronously
//     calls GetRTData() (we set m_bDeviceIsMultithreaded = false), which
//     maps the PREVIOUS fill of stagingBuf[idx] -- one frame latency, but
//     the correlator is time-smoothed anyway so that is invisible.
//
// Feature is off by default (per-preset AutoFocusEnable). The LaserSight
// path also kicks the correlator (same as DX11) so a single pipeline
// supports both user-facing features.

#include "Layer.h"
#include "ProfileVK.h"
#include "../S3DAPI/GlobalData.h"
#include "../S3DAPI/KeyboardHook.h"
#include "../S3DAPI/ImageProcessing.h"

#include <cstring>
#include <mutex>
#include <unordered_map>

namespace wiz3d { namespace vk {

namespace {

// ROI size. 512x64 interlaced-by-4 matches the DX11 defaults.
constexpr int kFrameSizeX     = 512;
constexpr int kFrameSizeY     = 64;
constexpr int kInterlaceStep  = 4;

// Bytes per pixel in the staging buffer. We ask for R8G8B8A8 unconditionally;
// the base class converter accepts R8G8B8A8_UNORM and B8G8R8A8_* via two
// switch arms, either of which is numerically fine for luminance.
constexpr VkDeviceSize kBytesPerPixel = 4;

} // namespace

// DX11's ShiftFinder11 analogue. One instance per swapchain.
class ShiftFinderVK : public ShiftFinder
{
public:
    ShiftFinderVK() = default;
    ~ShiftFinderVK() { ClearVK(); }

    bool Initialize(DeviceData* d, uint32_t swapW, uint32_t swapH, uint32_t swapImageCount, VkFormat bbFormat);
    void ClearVK();
    void RecordCopy(VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx);
    void FindShift(uint32_t imageIdx, uint32_t currentFrame);
    VkFormat BBFormat() const { return m_bbFormat; }

protected:
    virtual bool GetRTData() override;

private:
    DeviceData*                        m_d = nullptr;
    VkFormat                           m_bbFormat = VK_FORMAT_UNDEFINED;
    std::vector<VkBuffer>              m_stagingBufs;
    std::vector<VkDeviceMemory>        m_stagingMems;
    std::vector<uint8_t*>              m_mapped;
    VkDeviceSize                       m_perEyeSize  = 0;   // bytes per eye slot in the staging buffer
    uint32_t                           m_activeIdx   = 0;   // image idx whose staging buffer GetRTData should read
    bool                               m_sawFirst    = false;
};

bool ShiftFinderVK::Initialize(DeviceData* d, uint32_t swapW, uint32_t swapH, uint32_t swapImageCount, VkFormat bbFormat)
{
    if (m_bInitializationSuccessful) return true;
    if (!d || !swapImageCount) return false;

    // Screen-centre ROI -- 512x64 (4x interlaced) per eye, same math as DX11.
    const int cx = (int)swapW / 2;
    const int cy = (int)(swapH * 0.495f);
    RECT leftRect  = { cx - kFrameSizeX / 2, cy - kFrameSizeY * kInterlaceStep / 2,
                       cx + kFrameSizeX / 2, cy + kFrameSizeY * kInterlaceStep / 2 };
    RECT rightRect = leftRect;

    HRESULT hr = ShiftFinder::Initialize(&leftRect, &rightRect);
    if (FAILED(hr) || !m_bInitializationSuccessful) return false;

    // DX11 sets this to false so GetRTData runs synchronously on the main
    // thread (we Map the staging buffer on the caller's thread, not the
    // worker). Same deal here -- the Vulkan vkMap doesn't need special thread
    // affinity, but keeping the base in single-threaded GetRTData mode is
    // simpler.
    m_bDeviceIsMultithreaded = false;

    m_d = d;
    m_bbFormat = bbFormat;

    // Persistently-mapped staging buffer per swapchain image. Each image's
    // slot fits both eyes stacked: (left) then (right).
    m_perEyeSize = (VkDeviceSize)kFrameSizeX * kFrameSizeY * kInterlaceStep * kBytesPerPixel;
    const VkDeviceSize slotSize = m_perEyeSize * 2;

    m_stagingBufs.assign(swapImageCount, VK_NULL_HANDLE);
    m_stagingMems.assign(swapImageCount, VK_NULL_HANDLE);
    m_mapped.assign(swapImageCount, nullptr);

    for (uint32_t i = 0; i < swapImageCount; ++i)
    {
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bci.size = slotSize;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (d->CreateBuffer(d->device, &bci, nullptr, &m_stagingBufs[i]) != VK_SUCCESS) { ClearVK(); return false; }

        VkMemoryRequirements req = {};
        d->GetBufferMemoryRequirements(d->device, m_stagingBufs[i], &req);

        VkPhysicalDeviceMemoryProperties mp = {};
        d->inst->GetPhysicalDeviceMemoryProperties(d->physDev, &mp);
        uint32_t typeIdx = UINT32_MAX;
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t)
        {
            const auto flags = mp.memoryTypes[t].propertyFlags;
            if ((req.memoryTypeBits & (1u << t)) &&
                (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            { typeIdx = t; break; }
        }
        if (typeIdx == UINT32_MAX) { ClearVK(); return false; }

        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = typeIdx;
        if (d->AllocateMemory(d->device, &mai, nullptr, &m_stagingMems[i]) != VK_SUCCESS) { ClearVK(); return false; }
        if (d->BindBufferMemory(d->device, m_stagingBufs[i], m_stagingMems[i], 0) != VK_SUCCESS) { ClearVK(); return false; }
        void* mapped = nullptr;
        if (d->MapMemory(d->device, m_stagingMems[i], 0, slotSize, 0, &mapped) != VK_SUCCESS)
        { Log("[autofocus] MapMemory on staging slot %u failed; AutoFocus will stay off\n", i); ClearVK(); return false; }
        m_mapped[i] = (uint8_t*)mapped;
    }

    Log("AutoFocus: ShiftFinderVK ready (ROI %dx%d x4, %u staging slots, bbFmt=%d)\n",
        kFrameSizeX, kFrameSizeY, swapImageCount, (int)bbFormat);
    return true;
}

void ShiftFinderVK::ClearVK()
{
    // Base stops the worker thread + frees correlator buffers.
    ShiftFinder::Clear();

    if (m_d)
    {
        for (size_t i = 0; i < m_stagingBufs.size(); ++i)
        {
            if (m_mapped[i])      { m_d->UnmapMemory(m_d->device, m_stagingMems[i]); m_mapped[i] = nullptr; }
            if (m_stagingBufs[i]) { m_d->DestroyBuffer(m_d->device, m_stagingBufs[i], nullptr); m_stagingBufs[i] = VK_NULL_HANDLE; }
            if (m_stagingMems[i]) { m_d->FreeMemory(m_d->device, m_stagingMems[i], nullptr);    m_stagingMems[i] = VK_NULL_HANDLE; }
        }
    }
    m_stagingBufs.clear();
    m_stagingMems.clear();
    m_mapped.clear();
    m_d = nullptr;
    m_bbFormat = VK_FORMAT_UNDEFINED;
    m_sawFirst = false;
}

void ShiftFinderVK::RecordCopy(VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx)
{
    if (!m_bInitializationSuccessful || imageIdx >= m_stagingBufs.size()) return;
    if (!leftImg || !rightImg) return;

    // Caller guarantees leftImg + rightImg are in TRANSFER_SRC_OPTIMAL
    // (the main composite's pre-barriers already did this).
    const int cx = (int)(m_FrameSizeX);       // 512, screen-centre half-width from base
    const int cy = (int)(m_FrameSizeY * kInterlaceStep);  // 256

    // base's m_srcRect fields are in game-pixel coordinates (initialised from
    // Initialize's RECT*). Use m_dstPointLeft/Right for the staging offsets.
    VkBufferImageCopy regionL = {};
    regionL.bufferOffset = 0;
    regionL.bufferRowLength = 0;    // tight packing
    regionL.bufferImageHeight = 0;
    regionL.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    regionL.imageOffset = { (int32_t)m_srcRectLeft.left, (int32_t)m_srcRectLeft.top, 0 };
    regionL.imageExtent = { (uint32_t)(m_srcRectLeft.right - m_srcRectLeft.left),
                            (uint32_t)(m_srcRectLeft.bottom - m_srcRectLeft.top), 1 };
    m_d->CmdCopyImageToBuffer(cb, leftImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              m_stagingBufs[imageIdx], 1, &regionL);

    VkBufferImageCopy regionR = regionL;
    regionR.bufferOffset = m_perEyeSize;    // right eye starts in the second half of the slot
    regionR.imageOffset = { (int32_t)m_srcRectRight.left, (int32_t)m_srcRectRight.top, 0 };
    regionR.imageExtent = { (uint32_t)(m_srcRectRight.right - m_srcRectRight.left),
                            (uint32_t)(m_srcRectRight.bottom - m_srcRectRight.top), 1 };
    m_d->CmdCopyImageToBuffer(cb, rightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              m_stagingBufs[imageIdx], 1, &regionR);

    // The SAME frame's staging data isn't readable yet (GPU still executing).
    // Record the idx so NEXT time this image comes up for present, GetRTData
    // reads what we just recorded here.
    m_activeIdx = imageIdx;
    m_sawFirst = true;
}

void ShiftFinderVK::FindShift(uint32_t imageIdx, uint32_t currentFrame)
{
    if (!m_bInitializationSuccessful) return;
    if (!m_bThreadReady) return;      // worker still running the previous correlation
    // Base calls GetRTData synchronously on this thread, then ResumeThread
    // wakes the worker. Our GetRTData reads m_stagingBufs[m_activeIdx]; by
    // now the swapchain's per-image fence was waited on (Composite.cpp
    // line 320 WaitForFences) before the current cb was begun, so the
    // previous completion of imageIdx's copy is guaranteed.
    m_activeIdx = imageIdx;
    ShiftFinder::FindShift(currentFrame);
}

bool ShiftFinderVK::GetRTData()
{
    if (!m_sawFirst) return false;    // first frame: no data yet
    if (m_activeIdx >= m_mapped.size()) return false;
    const uint8_t* mapped = m_mapped[m_activeIdx];
    if (!mapped) return false;

    const DWORD interlacedPitch = (DWORD)kFrameSizeX * (DWORD)kBytesPerPixel * (DWORD)kInterlaceStep;
    const BYTE* srcL = mapped;
    const BYTE* srcR = mapped + m_perEyeSize;

    switch (m_bbFormat)
    {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        convert_R8G8B8A8_ToMonochrome((BYTE*)srcL, interlacedPitch, m_ImageLeft,  m_FrameSizeX);
        convert_R8G8B8A8_ToMonochrome((BYTE*)srcR, interlacedPitch, m_ImageRight, m_SearchAreaSizeX);
        break;
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        convert_X8R8G8B8_ToMonochrome((BYTE*)srcL, interlacedPitch, m_ImageLeft,  m_FrameSizeX);
        convert_X8R8G8B8_ToMonochrome((BYTE*)srcR, interlacedPitch, m_ImageRight, m_SearchAreaSizeX);
        break;
    default:
        return false;   // HDR / unknown: skip; AutoFocus stays off this frame
    }
    return true;
}

// ---- Device-wide singleton + public C API ------------------------------

namespace {

struct PerSwapchainState
{
    ShiftFinderVK finder;
    AutoFocus     af;
    uint32_t      shiftFrame = 0;
    unsigned      lastPreset = 0;
    float         lastSep    = 0.f;
    float         lastConv   = 0.f;
    bool          initTried  = false;
};

std::mutex& StateMu()
{
    static std::mutex m;
    return m;
}

// Key is the caller's chosen unique identity (VkSwapchainKHR from Composite,
// SwapchainInfo pointer from Weave). Values compare by the opaque handle;
// both callers hand us the same value across the pair of calls that need
// to share state, so pointer vs handle identity doesn't matter here.
std::unordered_map<const void*, PerSwapchainState>& StateMap()
{
    static std::unordered_map<const void*, PerSwapchainState> m;
    return m;
}

bool AutoFocusOrLaserSightWanted()
{
    // AutoFocus is per-preset; LaserSight is global. Either enables the
    // image-correlation pipeline (the DX11 path kicks on the union).
    const CameraPreset* p = gInfo.Input.GetActivePreset();
    const bool wantAF    = gInfo.Input.StereoActive && p && p->AutoFocusEnable;
    const bool wantLaser = gInfo.Input.LaserSightEnable != 0;
    return wantAF || wantLaser;
}

} // namespace

void AutoFocusRecordCopy(DeviceData* d, const void* scKey, SwapchainInfo& scInfo, VkCommandBuffer cb,
                        VkImage leftImg, VkImage rightImg, uint32_t imageIdx)
{
    if (!AutoFocusOrLaserSightWanted()) return;
    PerSwapchainState* s = nullptr;
    {
        std::lock_guard<std::mutex> g(StateMu());
        s = &StateMap()[scKey];
    }
    if (!s->initTried)
    {
        s->initTried = true;
        s->finder.Initialize(d, scInfo.ci.imageExtent.width, scInfo.ci.imageExtent.height,
                             (uint32_t)scInfo.images.size(), scInfo.ci.imageFormat);
    }
    if (!s->finder.IsInitializedSuccessfully()) return;
    s->finder.RecordCopy(cb, leftImg, rightImg, imageIdx);
}

void AutoFocusKick(const void* scKey, uint32_t imageIdx)
{
    if (!AutoFocusOrLaserSightWanted()) return;
    PerSwapchainState* s = nullptr;
    {
        std::lock_guard<std::mutex> g(StateMu());
        auto it = StateMap().find(scKey);
        if (it == StateMap().end()) return;
        s = &it->second;
    }
    if (!s->finder.IsInitializedSuccessfully()) return;

    // Preset / sep / conv changed? Invalidate the hold shift so AutoFocus
    // doesn't drift the user's hotkey nudge back under its smoothed delta.
    const CameraPreset* p = gInfo.Input.GetActivePreset();
    const unsigned curPreset = (unsigned)gInfo.Input.ActivePreset;
    const float    curSep    = p ? p->StereoBase  : 0.f;
    const float    curConv   = p ? p->One_div_ZPS : 0.f;
    if (curPreset != s->lastPreset || curSep != s->lastSep || curConv != s->lastConv)
    {
        s->finder.SetShiftToHoldInvalid(s->shiftFrame);
        s->lastPreset = curPreset;
        s->lastSep    = curSep;
        s->lastConv   = curConv;
    }

    s->finder.FindShift(imageIdx, s->shiftFrame);

    const bool wantAF = gInfo.Input.StereoActive && p && p->AutoFocusEnable;
    if (wantAF && s->finder.IsCalculationComplete() && s->finder.IsCurrentShiftValid())
    {
        // Hold the keyboard-hook lock the same way DX11 / DX9 do when writing
        // the convergence back (racey with Alt+Numpad +/- otherwise).
        gKbdHook.m_Access.Enter();
        s->af.UpdateZPS(&s->finder, gInfo.Input.GetActivePreset());
        gKbdHook.m_Access.Leave();
    }
    ++s->shiftFrame;
}

void AutoFocusDestroySwapchain(const void* scKey)
{
    std::lock_guard<std::mutex> g(StateMu());
    auto it = StateMap().find(scKey);
    if (it == StateMap().end()) return;
    it->second.finder.ClearVK();
    StateMap().erase(it);
}

void AutoFocusDestroyAll()
{
    std::lock_guard<std::mutex> g(StateMu());
    for (auto& kv : StateMap()) kv.second.finder.ClearVK();
    StateMap().clear();
}

}} // namespace wiz3d::vk

/*
* Project : wiz3D
* Copyright (C) wiz3D contributors 2026
*/

// The depth assist on the Vulkan layer: the image correlator (the fallback depth source), and the per-present step that
// feeds the auto-convergence / autofocus loops and the crosshair's aim depth (Shared\AutoConvergence.h,
// Shared\CrosshairPlacement.h) from the newest sample and publishes the convergence. One state per swapchain.
//
// Sources, newest new sample first, at most one per present: the depth grid (DepthSourceVK.cpp), else the correlator's
// centre disparity as an invW for both the nearest and the aim depth, else none (the loops hold). Each sample carries
// the StereoValues of the frame it was measured on: the loops take that frame's separation, and the correlator's
// disparity converts against that frame's separation and convergence. A depth sample also carries the map its cells were
// made with (the projection row, or the calibrated one, as the [assist] line says): convergence may not come nearer
// than twice that map's near plane (ConvergenceFloorFromNearPlane), held
// until the next sample fed; a correlator sample knows no near plane and sets no floor. Nothing is written into the
// preset.
//
// The correlator (S3DAPI ImageProcessing's ShiftFinder; its worker thread and SSE search are the base class's, this
// file feeds it): per present, a copy of every fourth row of a centred strip of both eye images into a staging slot per
// swapchain image, recorded in the composite's command buffer; at the next present of that image (after its fence) the
// slot is converted to the 8-bit luma the base compares, and the worker searches it. The base matches its left frame
// (F wide, the centre of the strip) against the right strip (S wide): GetCurrentShift() is the right eye's x minus
// the left eye's x of the matched content, in whole pixels of the eye images handed in (swapchain-sized, compared at
// full resolution: one luma byte per pixel). With a positive separation, positive is behind the screen plane. It is
// valid within about +-(S - F) / 2 - F / 16 pixels; S is sized from the swapchain width so that spans about 7% of it.
// It runs while a depth assist or the laser sight is on and the depth source has not produced a sample recently, on
// the side-by-side composite and the SR weave only (the other present paths record no copy).
//
// Swapchain formats it reads: B8G8R8A8 and R8G8B8A8 (UNORM or SRGB), A2B10G10R10 and A2R10G10B10 UNORM, and
// R16G16B16A16 SFLOAT (tone-mapped to 8 bits). Any other format makes no copies and has no correlator.

#include "Layer.h"
#include "ProfileVK.h"
#include "../S3DAPI/GlobalData.h"
#include "../S3DAPI/ImageProcessing.h"
#include "../Shared/AutoConvergence.h"
#include "../Shared/CrosshairPlacement.h"

#include <cstring>
#include <math.h>
#include <mutex>
#include <unordered_map>

namespace wiz3d { namespace vk {

namespace {

// Rows of the strip the base compares: every INTERLACE_STEP-th of SearchFrameSizeY, around FrameYCoordinate.
constexpr int kStripRows = 256;

uint32_t TexelBytes(VkFormat f)
{
    switch (f)
    {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 8;
    default:
        return 0;
    }
}

float HalfToFloat(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) { if (!man) bits = sign; else { const float v = ldexpf((float)man, -24); return sign ? -v : v; } }
    else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// One row of texels to the luma bytes the correlator compares. Any monotonic tone curve serves: it only has to keep
// texture distinct.
void RowToLuma(VkFormat f, const uint8_t* src, uint8_t* dst, int n)
{
    switch (f)
    {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
        for (int i = 0; i < n; ++i, src += 4) dst[i] = (uint8_t)((77 * src[0] + 150 * src[1] + 29 * src[2]) >> 8);
        break;
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
        for (int i = 0; i < n; ++i, src += 4) dst[i] = (uint8_t)((77 * src[2] + 150 * src[1] + 29 * src[0]) >> 8);
        break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    {
        const bool rLow = f == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        for (int i = 0; i < n; ++i, src += 4)
        {
            uint32_t v;
            memcpy(&v, src, 4);
            const uint32_t lo = v & 1023, g = (v >> 10) & 1023, hi = (v >> 20) & 1023;
            const uint32_t r = rLow ? lo : hi, b = rLow ? hi : lo;
            dst[i] = (uint8_t)((77 * r + 150 * g + 29 * b) >> 10);
        }
        break;
    }
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        for (int i = 0; i < n; ++i, src += 8)
        {
            uint16_t c[3];
            memcpy(c, src, 6);
            float y = 0.2126f * HalfToFloat(c[0]) + 0.7152f * HalfToFloat(c[1]) + 0.0722f * HalfToFloat(c[2]);
            if (!(y > 0.f)) y = 0.f;
            y = sqrtf(y / (1.f + y));   // linear scRGB, any brightness, to 0..1
            dst[i] = (uint8_t)(y * 255.f + 0.5f);
        }
        break;
    default:
        break;
    }
}

} // namespace

// One per swapchain: the readback of the strips and the conversion the base calls back for.
class ShiftFinderVK : public ShiftFinder
{
public:
    ShiftFinderVK() = default;
    ~ShiftFinderVK() { ClearVK(); }

    bool Initialize(DeviceData* d, uint32_t swapW, uint32_t swapH, uint32_t swapImageCount, VkFormat bbFormat);
    void ClearVK();
    void RecordCopy(VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx, const StereoValues& drawn, uint32_t frame);
    // Starts a search of slot imageIdx when the worker is idle and the slot holds a recent copy; false otherwise.
    bool FindShift(uint32_t imageIdx, uint32_t frame, uint32_t maxAge);
    const StereoValues& SlotValues(uint32_t imageIdx) const { return m_slotValues[imageIdx]; }

protected:
    virtual bool GetRTData() override;

private:
    DeviceData*                 m_d = nullptr;
    VkFormat                    m_format = VK_FORMAT_UNDEFINED;
    uint32_t                    m_bpp = 0;
    std::vector<VkBuffer>       m_bufs;
    std::vector<VkDeviceMemory> m_mems;
    std::vector<uint8_t*>       m_mapped;
    std::vector<uint32_t>       m_slotFrame;       // the present count a slot's copy was recorded in; UINT32_MAX none
    std::vector<StereoValues>   m_slotValues;      // what that frame was drawn with
    VkDeviceSize                m_leftBytes = 0;   // F * rows * bpp: the right strip follows
    uint32_t                    m_activeIdx = 0;   // the slot GetRTData converts
};

bool ShiftFinderVK::Initialize(DeviceData* d, uint32_t swapW, uint32_t swapH, uint32_t swapImageCount, VkFormat bbFormat)
{
    if (m_bInitializationSuccessful) return true;
    if (!d || !swapImageCount) return false;
    m_bpp = TexelBytes(bbFormat);
    if (!m_bpp)
    {
        Log("[assist] swapchain format %d has no correlator reader: no colour fallback for the depth assist\n", (int)bbFormat);
        return false;
    }
    // The right strip S wide around the centre; the base takes its left frame F (SearchFrameSizeX) from the middle of
    // it and searches +-(S - F) / 2, less its F / 16 local-minimum margin: S leaves about 7% of the width each way.
    const int frame = gInfo.SearchFrameSizeX & ~127;
    int strip = frame + 2 * ((int)(0.07f * (float)swapW) + frame / 16);
    strip = (strip + 3) & ~3;
    if (strip > (int)swapW) strip = (int)swapW & ~3;
    const int rows = (int)swapH < kStripRows ? (int)swapH : kStripRows;
    const int cx = (int)swapW / 2;
    const int cy = (int)(swapH * 0.495f);
    RECT rc = { cx - strip / 2, cy - rows / 2, cx - strip / 2 + strip, cy - rows / 2 + rows };
    if (rc.top < 0) { rc.bottom -= rc.top; rc.top = 0; }
    if (FAILED(ShiftFinder::Initialize(&rc, &rc)) || !m_bInitializationSuccessful) return false;
    // GetRTData runs on the presenting thread, inside FindShift, never on the worker.
    m_bDeviceIsMultithreaded = false;
    m_d = d;
    m_format = bbFormat;

    m_leftBytes = (VkDeviceSize)m_FrameSizeX * m_FrameSizeY * m_bpp;
    const VkDeviceSize slotSize = m_leftBytes + (VkDeviceSize)m_SearchAreaSizeX * m_FrameSizeY * m_bpp;
    m_bufs.assign(swapImageCount, VK_NULL_HANDLE);
    m_mems.assign(swapImageCount, VK_NULL_HANDLE);
    m_mapped.assign(swapImageCount, nullptr);
    m_slotFrame.assign(swapImageCount, UINT32_MAX);
    m_slotValues.assign(swapImageCount, StereoValues());
    for (uint32_t i = 0; i < swapImageCount; ++i)
    {
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bci.size = slotSize;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (d->CreateBuffer(d->device, &bci, nullptr, &m_bufs[i]) != VK_SUCCESS) { ClearVK(); return false; }
        VkMemoryRequirements req = {};
        d->GetBufferMemoryRequirements(d->device, m_bufs[i], &req);
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t typeIdx = FindMemoryType(d, req.memoryTypeBits, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, UINT32_MAX);
        if (typeIdx == UINT32_MAX) typeIdx = FindMemoryType(d, req.memoryTypeBits, host, UINT32_MAX);
        if (typeIdx == UINT32_MAX) { ClearVK(); return false; }
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = typeIdx;
        if (d->AllocateMemory(d->device, &mai, nullptr, &m_mems[i]) != VK_SUCCESS) { ClearVK(); return false; }
        if (d->BindBufferMemory(d->device, m_bufs[i], m_mems[i], 0) != VK_SUCCESS) { ClearVK(); return false; }
        void* mapped = nullptr;
        if (d->MapMemory(d->device, m_mems[i], 0, slotSize, 0, &mapped) != VK_SUCCESS)
        { Log("[assist] MapMemory on correlator slot %u failed; no colour fallback\n", i); ClearVK(); return false; }
        m_mapped[i] = (uint8_t*)mapped;
    }
    Log("[assist] correlator ready: strip %dx%d, frame %d, every %dth row, %u slots, format %d\n",
        m_SearchAreaSizeX, m_FrameSizeY, m_FrameSizeX, INTERLACE_STEP, swapImageCount, (int)bbFormat);
    return true;
}

void ShiftFinderVK::ClearVK()
{
    // The base stops its worker and frees its buffers.
    ShiftFinder::Clear();
    if (m_d)
        for (size_t i = 0; i < m_bufs.size(); ++i)
        {
            if (m_mapped[i]) m_d->UnmapMemory(m_d->device, m_mems[i]);
            if (m_bufs[i]) m_d->DestroyBuffer(m_d->device, m_bufs[i], nullptr);
            if (m_mems[i]) m_d->FreeMemory(m_d->device, m_mems[i], nullptr);
        }
    m_bufs.clear(); m_mems.clear(); m_mapped.clear(); m_slotFrame.clear(); m_slotValues.clear();
    m_d = nullptr;
    m_format = VK_FORMAT_UNDEFINED;
    m_bpp = 0;
}

// Both images in TRANSFER_SRC_OPTIMAL. Only the rows the base compares are copied, packed.
void ShiftFinderVK::RecordCopy(VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx, const StereoValues& drawn, uint32_t frame)
{
    if (!m_bInitializationSuccessful || imageIdx >= m_bufs.size() || !leftImg || !rightImg) return;
    VkBufferImageCopy regions[2 * 64];
    const int rows = m_FrameSizeY < 64 ? m_FrameSizeY : 64;
    for (int k = 0; k < rows; ++k)
    {
        VkBufferImageCopy& l = regions[k];
        l = {};
        l.bufferOffset = (VkDeviceSize)k * m_FrameSizeX * m_bpp;
        l.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        l.imageOffset = { (int32_t)m_srcRectLeft.left, (int32_t)(m_srcRectLeft.top + k * INTERLACE_STEP), 0 };
        l.imageExtent = { (uint32_t)m_FrameSizeX, 1, 1 };
        VkBufferImageCopy& r = regions[rows + k];
        r = l;
        r.bufferOffset = m_leftBytes + (VkDeviceSize)k * m_SearchAreaSizeX * m_bpp;
        r.imageOffset = { (int32_t)m_srcRectRight.left, (int32_t)(m_srcRectRight.top + k * INTERLACE_STEP), 0 };
        r.imageExtent = { (uint32_t)m_SearchAreaSizeX, 1, 1 };
    }
    m_d->CmdCopyImageToBuffer(cb, leftImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_bufs[imageIdx], (uint32_t)rows, regions);
    m_d->CmdCopyImageToBuffer(cb, rightImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_bufs[imageIdx], (uint32_t)rows, regions + rows);
    m_slotFrame[imageIdx] = frame;
    m_slotValues[imageIdx] = drawn;
}

// Called after this image's fence was waited for (Composite.cpp, Weave.cpp), so its last copy has landed.
bool ShiftFinderVK::FindShift(uint32_t imageIdx, uint32_t frame, uint32_t maxAge)
{
    if (!m_bInitializationSuccessful || !m_bThreadReady || imageIdx >= m_bufs.size()) return false;
    if (m_slotFrame[imageIdx] == UINT32_MAX || frame - m_slotFrame[imageIdx] > maxAge) return false;
    m_activeIdx = imageIdx;
    ShiftFinder::FindShift(frame);
    return true;
}

bool ShiftFinderVK::GetRTData()
{
    if (m_activeIdx >= m_mapped.size() || !m_mapped[m_activeIdx]) return false;
    const uint8_t* src = m_mapped[m_activeIdx];
    const int rows = m_FrameSizeY < 64 ? m_FrameSizeY : 64;
    for (int k = 0; k < rows; ++k)
    {
        RowToLuma(m_format, src + (size_t)k * m_FrameSizeX * m_bpp, m_ImageLeft + (size_t)k * m_FrameSizeX, m_FrameSizeX);
        RowToLuma(m_format, src + m_leftBytes + (size_t)k * m_SearchAreaSizeX * m_bpp, m_ImageRight + (size_t)k * m_SearchAreaSizeX,
                  m_SearchAreaSizeX);
    }
    return true;
}

// ---- Per-swapchain state -------------------------------------------------------------------------------------------

namespace {

// Presents without a depth sample after which the correlator takes over.
constexpr uint32_t kDepthStaleFrames = 30;

struct PerSwapchainState
{
    ShiftFinderVK finder;
    bool          initTried = false;
    uint32_t      width = 0, images = 0;
    // A search in flight, and the values of the frame it measures.
    bool          pending = false;
    StereoValues  pendingValues;
    // The newest finished search, taken by DepthAssistPresent once.
    bool          haveResult = false;
    bool          resultValid = false;
    int           resultShift = 0;
    StereoValues  resultValues;

    uint64_t      depthSeq = 0;           // the last depth readback taken
    uint32_t      lastDepthFrame = UINT32_MAX;
    DepthGridSample grid;

    stereo::AutoConvergenceState ac;
    stereo::AutofocusState       af;
    stereo::AimDepthState        aim;
    // Both loops' minConvergence: that of the latest sample fed, held between samples (the loops recompute their
    // targets every step from what they hold). Twice the near plane after a depth-buffer sample, 0 (none) after a
    // correlator one; 0 again whenever the loops reset.
    float         minConvergence = 0.f;
    float         lastManual = 0.f;
    long long     lastTick = 0;
    ULONGLONG     logAt = 0;
};

std::mutex& StateMu()
{
    static std::mutex m;
    return m;
}

std::unordered_map<const void*, PerSwapchainState>& StateMap()
{
    static std::unordered_map<const void*, PerSwapchainState> m;
    return m;
}

PerSwapchainState& StateFor(SwapchainInfo& sc)
{
    std::lock_guard<std::mutex> g(StateMu());
    return StateMap()[&sc];
}

bool CorrelatorWanted(DeviceData* d, const PerSwapchainState& s)
{
    const DataInput& in = gInfo.Input;
    const bool assist = in.StereoActive && in.ActivePreset < 3 && in.Preset[in.ActivePreset].DepthAssist != DEPTH_ASSIST_OFF;
    if (!assist && !in.LaserSightEnable) return false;
    // The depth source is the better one: the correlator only runs while it has gone quiet.
    return s.lastDepthFrame == UINT32_MAX || d->frames - s.lastDepthFrame > kDepthStaleFrames;
}

// A search that has finished becomes the newest result.
void Harvest(PerSwapchainState& s)
{
    if (!s.pending || !s.finder.IsCalculationComplete()) return;
    s.pending = false;
    s.haveResult = true;
    s.resultValid = s.finder.IsCurrentShiftValid();
    s.resultShift = s.finder.GetCurrentShift();
    s.resultValues = s.pendingValues;
}

} // namespace

void AutoFocusRecordCopy(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx)
{
    PerSwapchainState& s = StateFor(sc);
    if (!CorrelatorWanted(d, s)) return;
    if (!s.initTried)
    {
        s.initTried = true;
        s.width = sc.ci.imageExtent.width;
        s.images = (uint32_t)sc.images.size();
        s.finder.Initialize(d, sc.ci.imageExtent.width, sc.ci.imageExtent.height, s.images, sc.ci.imageFormat);
    }
    if (!s.finder.IsInitializedSuccessfully()) return;
    s.finder.RecordCopy(cb, leftImg, rightImg, imageIdx, StereoValuesPresented(d), d->frames);
}

void AutoFocusKick(DeviceData* d, SwapchainInfo& sc, uint32_t imageIdx)
{
    PerSwapchainState& s = StateFor(sc);
    if (!s.finder.IsInitializedSuccessfully()) return;
    Harvest(s);
    if (!CorrelatorWanted(d, s)) return;
    // A copy is used only while it is from this image's previous present.
    if (s.finder.FindShift(imageIdx, d->frames, s.images + 2))
    {
        s.pending = true;
        s.pendingValues = s.finder.SlotValues(imageIdx);
    }
}

void DepthAssistPresent(DeviceData* d, SwapchainInfo& sc)
{
    using namespace stereo;
    PerSwapchainState& s = StateFor(sc);
    const long long now = PerfNow();
    const float dt = s.lastTick ? (float)(PerfMs(now - s.lastTick) * 0.001) : 0.f;
    s.lastTick = now;
    const StereoValues cur = StereoValuesNow(d);
    const float eyeWidth = (float)sc.ci.imageExtent.width;

    // The newest new sample: depth, else the correlator, else none.
    float nearest = kNoDepthSample, aim = kNoDepthSample;
    StereoValues measured = cur;
    const char* source = "none";
    if (DepthSourceLatest(d, s.depthSeq, &s.grid))
    {
        s.depthSeq = s.grid.seq;
        s.lastDepthFrame = d->frames;
        s.haveResult = false;   // older than the depth sample, and not the source while depth is
        const DepthGrid grid = MakeDepthGrid(s.grid.cells, kDepthGridWidth, kDepthGridHeight, kDepthGridWidth, s.grid.skyInvW);
        // "Nearest" over what the composite shows of the eye (its edge crop for that frame's separation).
        int32_t x0 = 0, x1 = (int32_t)sc.ci.imageExtent.width;
        EdgeCropSpan(s.grid.values.sep, (int32_t)sc.ci.imageExtent.width, Vk().VKEdgeCrop, &x0, &x1);
        const FrameRect displayed = MakeFrameRect((float)x0 / eyeWidth, 0.f, (float)x1 / eyeWidth, 1.f);
        nearest = NearestInvW(grid, displayed);
        // The aim at the eye image's own centre, where the game's crosshair and LaserSightDrawEyes are: the crop moves
        // the displayed rectangle's centre off it. The grid is the left eye's, the game's own camera (e = 0): no
        // lateral correction.
        const float offset = EyeSampleOffset(0.f, s.grid.values.conv, AimDepthInvW(s.aim, s.grid.values.conv));
        aim = AimInvW(grid, FullFrame(), offset);
        measured = s.grid.values;
        source = s.grid.mapKind == DepthMapCalibrated ? "depth (calibrated map)" : "depth (projection row)";
        // The near plane through the map the cells were made with, and the depth range it was composed with.
        DepthMap composed;
        composed.a = s.grid.mapA;
        composed.b = s.grid.mapB;
        s.minConvergence = ConvergenceFloorFromNearPlane(NearPlaneInvW(composed, s.grid.minDepth, s.grid.maxDepth));
    }
    else
    {
        Harvest(s);
        if (s.haveResult)
        {
            s.haveResult = false;
            if (s.resultValid)
            {
                const StereoValues& v = s.resultValues;
                const float invW = InvWFromDisparity((float)s.resultShift, DisparityRightMinusLeft, 0.5f * v.sep, v.conv, eyeWidth);
                if (IsDepthSample(invW)) { nearest = aim = invW; measured = v; source = "colour"; s.minConvergence = 0.f; }
            }
        }
    }

    // The loops: both every step, so the one not selected resets and switching snaps back to manual.
    const float separation = 0.5f * (IsDepthSample(nearest) || IsDepthSample(aim) ? measured.sep : cur.sep);
    const float manual = cur.convManual;
    const bool autoConv = cur.depthAssist == DEPTH_ASSIST_AUTOCONVERGENCE;
    const bool autoFocus = cur.depthAssist == DEPTH_ASSIST_AUTOFOCUS;
    const bool manualChanged = manual != s.lastManual;
    s.lastManual = manual;
    const float ac = UpdateAutoConvergence(s.ac, autoConv, separation, manual, cur.budget, s.minConvergence, nearest, dt);
    const float af = UpdateAutofocus(s.af, autoFocus, separation, manual, manualChanged, aim, gInfo.ShiftSpeed, s.minConvergence, dt);
    UpdateAimDepth(s.aim, aim, cur.conv, dt);
    const bool assisting = (autoConv || autoFocus) && separation > 0.f && manual > 0.f;
    if (!assisting) s.minConvergence = 0.f;   // the loops have reset
    const float result = autoConv ? ac : af;
    PublishAssistConvergence(assisting ? result : 0.f);

    if (gInfo.CollectDebugInformation && (autoConv || autoFocus || gInfo.Input.LaserSightEnable))
    {
        const ULONGLONG tick = GetTickCount64();
        if (tick >= s.logAt)
        {
            s.logAt = tick + 1000;
            const float aimInvW = AimDepthInvW(s.aim, cur.conv);
            Log("[assist] source=%s nearest invW=%.4g (z %.4g) aim invW=%.4g (z %.4g) smoothed aim z %.4g | mode=%d target=%.4g "
                "applied=%.4g manual=%.4g rendering=%.4g floor=%.4g sep=%.4f budget=%.4f\n",
                source, nearest, nearest > 0.f ? 1.f / nearest : 0.f, aim, aim > 0.f ? 1.f / aim : 0.f,
                aimInvW > 0.f ? 1.f / aimInvW : 0.f, cur.depthAssist, autoConv ? s.ac.target : s.af.target,
                assisting ? result : manual, manual, cur.conv, s.minConvergence, separation, cur.budget);
        }
    }
}

float AimDepthFor(DeviceData* d, SwapchainInfo& sc)
{
    PerSwapchainState& s = StateFor(sc);
    return stereo::AimDepthInvW(s.aim, StereoValuesPresented(d).conv);
}

void AutoFocusDestroySwapchain(SwapchainInfo& sc)
{
    std::lock_guard<std::mutex> g(StateMu());
    auto it = StateMap().find(&sc);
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

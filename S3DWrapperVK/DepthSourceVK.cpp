/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Scene depth for the depth assist and the crosshair (docs\stereo_controls_migration_plan.md, "Depth readback").
//
// Which buffer: the left eye's depth attachment (the game's own image; the right eye's is its sibling) that holds the
// most stereo draws a present, on a presented-aspect target at least a quarter of the swapchain wide. A depth cleared
// inside a pass counts only the draws after the clear, so a first-person weapon drawn over a cleared depth never stands
// in for the scene. Each image's draws per present are averaged, and the chosen image stays until another has half as
// many again (kSwitchRatio): an emulator that alternates two scene depths, or whose presents fall mid-frame, keeps one.
//
// When: at the end of a pass on that image with at least half its best pass's draws, at most one a frame and 30 a
// second (the loops take sparse, late samples), in the game's own command buffer (CommandBuffer.cpp EndPass, after the
// right eye's replay of that pass): the only point where the depth aspect's layout is known exactly, the render pass's
// finalLayout or the dynamic attachment's imageLayout, so the layout the reduction moves it out of and back into is
// the one the game's next command expects. The pass is refused, and the correlator stays the source, when the layout is not one a
// depth/stencil image can be moved out of and back into exactly (a feedback loop, a depth-only layout on an image with
// stencil, stencil in another layout), when the attachment is not stored, when it is not the left eye's (shared
// depth), or when the command buffer's state rules the dispatch out (DepthPassInfo::stateRefusal: state the layer
// could not put back exactly, or the game's conditional rendering active). Passes inside secondary command buffers,
// suspended or resumed dynamic rendering and the work of NGX or Streamline are never stereo passes and never reach here.
//
// How: the image goes to DEPTH_STENCIL_READ_ONLY_OPTIMAL (both aspects of the view's one subresource), one compute
// dispatch reduces the render area to 64 x 36 cells of (min, max) stored depth into one slot of a host-visible
// buffer, and the layout goes back. The caller restores the compute pipeline, sets and push constants the dispatch
// disturbed. Each depth subresource read has its own views (its image's and its sibling's) and descriptor set, kept
// until its image is destroyed (the sibling outlives it): a command buffer recorded once and submitted again keeps
// naming them. No a or b goes to the GPU: the map is applied on
// the CPU when the slot is read, to whichever of the two
// extremes gives the larger invW, which is exactly the maximum of a + b * depth over the cell. So the reduction
// carries no per-frame constants, and the map read back is the one current at the submit, the same one the frame's
// constants path used.
//
// Readback: each submit holding a reduction is followed by an empty submit on the same queue with a fence; a slot is
// read at a present once every fence it collected has signalled, never waited for. Each slot (one frame's reduction)
// keeps the StereoValues its submit drew with (the stereo buffer write ahead of it) and the camera's depth row. A
// command buffer submitted a second time, or one recorded for a slot since reused, makes that slot's sample void.
//
// Depth map: the camera projection the constants path detects (Constants.cpp, DeviceData::cameraZRow) and the
// viewport depth range most of the pass's draws used. A game with no detected projection (the shader path,
// DetectInverseMatrix 0: most emulators) has its map measured from the stereo pair instead (DepthCalibration.h):
//
// Calibration rows: on a calibration frame the same point also copies depthcal::kRows rows of both eyes' depth over the
// viewport span most of the pass's draws used (the middle half of the render area's height, at most
// depthcal::kRowSamples samples a row) into the slot after the cells: a second dispatch, reading the left image and its
// sibling (the same subresource, which the right eye's replay of this pass has just left in the same layout), both
// moved to DEPTH_STENCIL_READ_ONLY_OPTIMAL around the two dispatches and back. Only when the view has a sibling view
// (the replay drew into the sibling). The rows are fitted when the slot is read, against the separation and
// convergence the frame was drawn with: the values its submit's stereo buffer write held (StereoParamsFlush), which
// must agree across the slot's submits (a convergence the depth assist moved in between voids the rows, not the cells). The fit's map is trusted only once several calibration frames agree
// (depthcal::Tracker); until then no cell is mapped and the correlator stays the source. Calibration frames come every
// kCalibrateMs until a map is trusted, every kCheckMs after (kCalibrateMs again while a check has failed). With a
// projection row they come only with CollectDebugInformation, every kCrossCheckMs, as a logged cross-check that never
// replaces the row. None while the separation is 0 or the convergence not positive.
//
// A profile with DepthAssistDepthBuffer 0 (DepthSourceAllowed) keeps the game's depth images as they are: no sampled
// usage is added and no pass is reduced.

#include "Layer.h"
#include "ProfileVK.h"
#include "DepthCalibration.h"
#include "../S3DAPI/GlobalData.h"
#include "../Shared/DepthSource.h"

#include <algorithm>

namespace wiz3d { namespace vk {

namespace {

#include "DepthReduceComp.inc"

static_assert(stereo::kDepthGridWidth * stereo::kDepthGridHeight == sizeof(DepthGridSample::cells) / sizeof(float),
              "DepthGridSample holds one grid");

const uint32_t kGridW = (uint32_t)stereo::kDepthGridWidth, kGridH = (uint32_t)stereo::kDepthGridHeight;
const uint32_t kSlots = 8;             // frames a readback can be outstanding
const unsigned kMinSceneDraws = 16;    // a pass with fewer is no scene (a menu, a weapon over a cleared depth)
// Reductions about 30 a second at most, as the DX9 backend samples: a little under its period apart, so a game at 30
// frames a second whose frames come a little early still has every one sampled.
const double kMinIntervalMs = 0.9 * 1000.0 / 30.0;
// The scene depth's choice: each depth image's draws per present, averaged with this weight; another image takes over
// only when its average is kSwitchRatio times the chosen one's (or the chosen one is gone).
const float kChoiceEma = 0.1f, kSwitchRatio = 1.5f;
const unsigned kViewCap = 64;          // depth subresources kept (two views, one descriptor set each) until their image is destroyed
// A slot: the grid's (min, max) pairs, then the calibration rows' (left, right) pairs.
const uint32_t kRowsBase = kGridW * kGridH;
const uint32_t kRowPairs = (uint32_t)(depthcal::kRows * depthcal::kRowSamples);
const ULONGLONG kCalibrateMs = 200, kCheckMs = 2000, kCrossCheckMs = 5000;   // calibration frames: see the top

// Keep in sync with depth_reduce.comp's push_constant blocks (as is, and with ROWS); one range holds either.
struct ReducePush { int32_t ox, oy, ex, ey; uint32_t gx, gy; };
struct RowsPush { int32_t ox, oy, sx, sy; uint32_t count, rows, base; };

bool HasStencil(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool IsDepthFormat(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D32_SFLOAT || HasStencil(f);
}

// A layout the depth aspect can be taken out of to DEPTH_STENCIL_READ_ONLY_OPTIMAL and put back into, with the whole
// subresource (both aspects of a combined format) in it. Depth-only layouts describe only the depth aspect, so they
// are taken from images without stencil alone.
bool RestorableLayout(VkImageLayout l, bool stencil)
{
    switch (l)
    {
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_GENERAL:
    case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
        return true;
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        return !stencil;
    default:
        return false;   // feedback loops, present, transfer, undefined
    }
}

} // namespace

struct DepthSource
{
    std::mutex m;
    // The reduction single-sampled and multisampled (sample 0), the calibration rows the same two ways.
    VkShaderModule        mod[4] = {};
    VkPipeline            pipe[4] = {};
    VkSampler             sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkDescriptorPool      pool = VK_NULL_HANDLE;
    VkBuffer              buf = VK_NULL_HANDLE;
    VkDeviceMemory        mem = VK_NULL_HANDLE;
    const uint8_t*        mapped = nullptr;
    VkDeviceSize          slotBytes = 0, slotStride = 0;

    // A depth subresource's views: of the game's image (binding 0) and of its sibling (binding 2, the rows only).
    struct View { VkImage image; uint32_t mip, layer; VkImageView view, right; VkDescriptorSet set; bool ms; };
    std::vector<View> views;

    struct Slot
    {
        uint32_t frame = UINT32_MAX;       // the present count it was recorded in; UINT32_MAX free
        unsigned recorded = 0, submitted = 0;
        bool     invalid = false;
        std::vector<VkFence> fences;
        bool     haveValues = false;
        StereoValues values;               // what its first submit drew with (StereoParamsFlush's written values)
        uint64_t zRow = 0;                 // cameraZRow at its first submit
        float    minDepth = 0.f, maxDepth = 1.f;
        bool     convMoved = false;        // its submits disagree on the convergence: the rows are void
        // Calibration rows recorded into it: their layout, and what they are fitted with.
        bool     rows = false;
        uint32_t rowCount = 0, rowStep = 0;   // samples per row, texels apart
        float    rowVpWidth = 0.f;            // the viewport width the clip shift spans, texels
        double   quantum = 0.0;               // the format's depth step (depthcal::Rows::quantum)
    };
    Slot slots[kSlots];
    std::vector<VkFence> spareFences;

    // This frame's passes per depth image; each image's draws per present averaged (kChoiceEma) and its largest pass
    // (fading by as much), and the one chosen from them.
    struct Tally { VkImage image; uint32_t mip, layer; unsigned draws, bestPass; };
    std::vector<Tally> tally;
    struct Candidate { VkImage image; uint32_t mip, layer; float draws, bestPass; };
    std::vector<Candidate> candidates;
    VkImage  chosen = VK_NULL_HANDLE;
    uint32_t chosenMip = 0, chosenLayer = 0;
    unsigned chosenPass = 0;
    // The last reduction recorded: its present count, and when (PerfNow).
    uint32_t  recordedFrame = UINT32_MAX;
    long long recordedAt = 0;

    DepthGridSample latest;
    uint64_t seq = 0;

    // Calibration (DepthCalibration.h): whether the next reduction takes rows, when the policy next asks, the map learned so far, the estimator's scratch and the rows read back.
    bool      rowsWanted = false;
    ULONGLONG rowsAt = 0;
    depthcal::Tracker tracker;
    depthcal::Scratch scratch;
    std::vector<float> rowL, rowR;
    bool        calStarted = false;
    const char* cannot = "";               // why no calibration frame can be taken now ("" none), logged on change

    // Telemetry, per log window (600 presents from logAt).
    unsigned nRecorded = 0, nRead = 0, nVoid = 0, nBusy = 0, nUnmapped = 0, nSkipped = 0;
    unsigned nCal = 0, nCalAccepted = 0, nRowsVoid = 0;
    uint32_t logAt = 2;
    const char* lastRefusal = "";
    const char* calWhy = "";               // why the window's last calibration frame was not accepted
};

namespace {

void Refuse(DepthSource* ds, const char* why)
{
    ds->lastRefusal = why;
}

bool CreatePipelines(DeviceData* d, DepthSource& ds)
{
    VkSamplerCreateInfo sci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (d->CreateSampler(d->device, &sci, nullptr, &ds.sampler) != VK_SUCCESS) return false;

    // 0 the game's depth, 1 the slot, 2 its sibling's depth (the rows only: the reduction never reads it, so its layout
    // outside a rows dispatch does not matter).
    VkDescriptorSetLayoutBinding b[3] = {};
    b[0].binding = 0;
    b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b[0].descriptorCount = 1;
    b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[0].pImmutableSamplers = &ds.sampler;
    b[1].binding = 1;
    b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    b[1].descriptorCount = 1;
    b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[2] = b[0];
    b[2].binding = 2;
    VkDescriptorSetLayoutCreateInfo lci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    lci.bindingCount = 3;
    lci.pBindings = b;
    if (d->CreateDescriptorSetLayout(d->device, &lci, nullptr, &ds.setLayout) != VK_SUCCESS) return false;

    static_assert(sizeof(RowsPush) >= sizeof(ReducePush), "one push range holds either block");
    const VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RowsPush) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &ds.setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (d->CreatePipelineLayout(d->device, &plci, nullptr, &ds.layout) != VK_SUCCESS) return false;

    const uint32_t* code[4] = { kDepthReduceCompSpv, kDepthReduceMsCompSpv, kDepthRowsCompSpv, kDepthRowsMsCompSpv };
    const size_t size[4] = { sizeof(kDepthReduceCompSpv), sizeof(kDepthReduceMsCompSpv), sizeof(kDepthRowsCompSpv),
                             sizeof(kDepthRowsMsCompSpv) };
    for (int i = 0; i < 4; ++i)
    {
        VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        smci.codeSize = size[i];
        smci.pCode = code[i];
        if (d->CreateShaderModule(d->device, &smci, nullptr, &ds.mod[i]) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = ds.mod[i];
        cpci.stage.pName = "main";
        cpci.layout = ds.layout;
        if (d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &ds.pipe[i]) != VK_SUCCESS) return false;
    }

    const VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kViewCap },
                                         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, kViewCap } };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = kViewCap;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = ps;
    if (d->CreateDescriptorPool(d->device, &dpci, nullptr, &ds.pool) != VK_SUCCESS) return false;

    // One slot per outstanding frame: per cell (min, max) as two floats, then room for the calibration rows' (left,
    // right) pairs (written on calibration frames only).
    VkDeviceSize align = d->props.limits.minStorageBufferOffsetAlignment;
    if (align < 16) align = 16;
    ds.slotBytes = (VkDeviceSize)(kRowsBase + kRowPairs) * 2 * sizeof(float);
    ds.slotStride = (ds.slotBytes + align - 1) / align * align;
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.size = ds.slotStride * kSlots;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (d->CreateBuffer(d->device, &bci, nullptr, &ds.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, ds.buf, &req);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = req.size;
    // Read by the CPU only: cached where the device offers it with coherence.
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, UINT32_MAX);
    if (mai.memoryTypeIndex == UINT32_MAX) mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, host, UINT32_MAX);
    if (mai.memoryTypeIndex == UINT32_MAX) return false;
    if (d->AllocateMemory(d->device, &mai, nullptr, &ds.mem) != VK_SUCCESS) return false;
    if (d->BindBufferMemory(d->device, ds.buf, ds.mem, 0) != VK_SUCCESS) return false;
    void* p = nullptr;
    if (d->MapMemory(d->device, ds.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
    ds.mapped = (const uint8_t*)p;
    return true;
}

void DestroyResources(DeviceData* d, DepthSource& ds)
{
    for (const DepthSource::View& v : ds.views)
    {
        if (v.view) d->DestroyImageView(d->device, v.view, nullptr);
        if (v.right) d->DestroyImageView(d->device, v.right, nullptr);
    }
    ds.views.clear();
    for (DepthSource::Slot& s : ds.slots)
    {
        for (VkFence f : s.fences) d->DestroyFence(d->device, f, nullptr);
        s.fences.clear();
    }
    for (VkFence f : ds.spareFences) d->DestroyFence(d->device, f, nullptr);
    ds.spareFences.clear();
    if (ds.mapped) d->UnmapMemory(d->device, ds.mem);
    if (ds.buf) d->DestroyBuffer(d->device, ds.buf, nullptr);
    if (ds.mem) d->FreeMemory(d->device, ds.mem, nullptr);
    if (ds.pool) d->DestroyDescriptorPool(d->device, ds.pool, nullptr);
    for (int i = 0; i < 4; ++i)
    {
        if (ds.pipe[i]) d->DestroyPipeline(d->device, ds.pipe[i], nullptr);
        if (ds.mod[i]) d->DestroyShaderModule(d->device, ds.mod[i], nullptr);
        ds.pipe[i] = VK_NULL_HANDLE;
        ds.mod[i] = VK_NULL_HANDLE;
    }
    if (ds.layout) d->DestroyPipelineLayout(d->device, ds.layout, nullptr);
    if (ds.setLayout) d->DestroyDescriptorSetLayout(d->device, ds.setLayout, nullptr);
    if (ds.sampler) d->DestroySampler(d->device, ds.sampler, nullptr);
    ds.mapped = nullptr;
    ds.buf = VK_NULL_HANDLE; ds.mem = VK_NULL_HANDLE; ds.pool = VK_NULL_HANDLE;
    ds.layout = VK_NULL_HANDLE; ds.setLayout = VK_NULL_HANDLE; ds.sampler = VK_NULL_HANDLE;
}

// ds.m held. The views and set for one subresource of a depth image and of its sibling, made on first use. An entry
// lives until its image is destroyed (DepthSourceForgetImage, before the sibling, which is retired later) or the
// device is: a command buffer recorded once and submitted every frame keeps naming its set, so no entry is ever given
// up for another while its image lives. A full cache makes no more.
DepthSource::View* ViewFor(DeviceData* d, DepthSource& ds, VkImage image, VkImage sibling, const VkImageCreateInfo& ci,
                           uint32_t mip, uint32_t layer)
{
    for (DepthSource::View& v : ds.views)
        if (v.image == image && v.mip == mip && v.layer == layer) return &v;
    if (ds.views.size() >= kViewCap) return nullptr;
    DepthSource::View v = {};
    v.image = image; v.mip = mip; v.layer = layer; v.ms = ci.samples != VK_SAMPLE_COUNT_1_BIT;
    VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = ci.format;
    vci.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, mip, 1, layer, 1 };
    if (d->CreateImageView(d->device, &vci, nullptr, &v.view) != VK_SUCCESS) return nullptr;
    // The sibling is made from the same create info (Resources.cpp), sampled usage included.
    vci.image = sibling;
    if (d->CreateImageView(d->device, &vci, nullptr, &v.right) != VK_SUCCESS)
    {
        d->DestroyImageView(d->device, v.view, nullptr);
        return nullptr;
    }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = ds.pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ds.setLayout;
    if (d->AllocateDescriptorSets(d->device, &ai, &v.set) != VK_SUCCESS)
    {
        d->DestroyImageView(d->device, v.view, nullptr);
        d->DestroyImageView(d->device, v.right, nullptr);
        return nullptr;
    }
    const VkDescriptorImageInfo ii = { VK_NULL_HANDLE, v.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const VkDescriptorImageInfo ri = { VK_NULL_HANDLE, v.right, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const VkDescriptorBufferInfo bi = { ds.buf, 0, ds.slotBytes };
    VkWriteDescriptorSet w[3] = {};
    w[0].sType = w[1].sType = w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = w[1].dstSet = w[2].dstSet = v.set;
    w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &ii;
    w[1].dstBinding = 1; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC; w[1].pBufferInfo = &bi;
    w[2].dstBinding = 2; w[2].descriptorCount = 1; w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[2].pImageInfo = &ri;
    d->UpdateDescriptorSets(d->device, 3, w, 0, nullptr);
    ds.views.push_back(v);
    Log("[depth] reading %ux%u fmt=%d samples=%u mip %u layer %u for the depth assist\n", ci.extent.width, ci.extent.height,
        (int)ci.format, (unsigned)ci.samples, mip, layer);
    return &ds.views.back();
}

bool SlotBusy(const DeviceData* d, const DepthSource::Slot& s)
{
    if (s.frame == UINT32_MAX) return false;
    // Recorded and never submitted for a whole ring: abandoned.
    if (s.fences.empty()) return d->frames - s.frame < kSlots;
    return true;   // fenced and not yet read
}

void FreeSlot(DeviceData* d, DepthSource& ds, DepthSource::Slot& s)
{
    if (!s.fences.empty())
    {
        d->ResetFences(d->device, (uint32_t)s.fences.size(), s.fences.data());
        ds.spareFences.insert(ds.spareFences.end(), s.fences.begin(), s.fences.end());
    }
    s = DepthSource::Slot();
}

} // namespace

bool DepthSourceAllowed(const DeviceData* d)
{
    return d->stereoEnabled && gInfo.DepthAssistDepthBuffer;
}

bool DepthSourcePassEnd(DeviceData* d, VkCommandBuffer cb, const DepthPassInfo& p, DepthRecord* out)
{
    if (!d->depthWanted.load(std::memory_order_acquire)) return false;
    DepthSource* ds = d->depthSource;
    if (!ds || !p.view || !p.draws) return false;

    VkImage image = VK_NULL_HANDLE, sibling = VK_NULL_HANDLE;
    VkImageCreateInfo ci = {};
    VkImageSubresourceRange range = {};
    bool viewSibling = false;   // the pass's view has a sibling view: the right eye's replay drew into the sibling
    {
        std::shared_lock<std::shared_mutex> g(d->lock);
        auto vit = d->views.find(p.view);
        if (vit == d->views.end()) return false;
        image = vit->second.image;
        range = vit->second.range;
        viewSibling = vit->second.sibling != VK_NULL_HANDLE;
        auto iit = d->images.find(image);
        if (iit == d->images.end()) return false;
        ci = iit->second.ci;
        sibling = iit->second.sibling;
    }
    const bool doubled = sibling != VK_NULL_HANDLE;
    std::lock_guard<std::mutex> g(ds->m);
    const char* why = nullptr;
    const bool stencil = HasStencil(ci.format);
    const uint32_t mw = (std::max)(1u, ci.extent.width >> range.baseMipLevel), mh = (std::max)(1u, ci.extent.height >> range.baseMipLevel);
    if (!IsDepthFormat(ci.format)) why = "format";
    else if (!doubled) why = "shared depth (not the left eye's own)";
    else if (!(ci.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) why = "not sampleable";
    else if (ci.imageType != VK_IMAGE_TYPE_2D) why = "not 2D";
    else if (!d->bbSize.width || OffAspect(mw, mh, d->bbSize) || mw * 4 < d->bbSize.width) why = "not presented-size";
    if (why) { Refuse(ds, why); return false; }

    // Tallied whatever the layout, so a pass that cannot be read still wins the choice and shows in the log.
    DepthSource::Tally* t = nullptr;
    for (DepthSource::Tally& e : ds->tally)
        if (e.image == image && e.mip == range.baseMipLevel && e.layer == range.baseArrayLayer) { t = &e; break; }
    if (!t && ds->tally.size() < 64)
    {
        ds->tally.push_back({ image, range.baseMipLevel, range.baseArrayLayer, 0, 0 });
        t = &ds->tally.back();
    }
    if (t) { t->draws += p.draws; t->bestPass = (std::max)(t->bestPass, p.draws); }

    if (image != ds->chosen || range.baseMipLevel != ds->chosenMip || range.baseArrayLayer != ds->chosenLayer ||
        p.draws * 2 < ds->chosenPass)
        return false;
    // One reduction a frame, at most 30 a second: the loops take sparse, late samples.
    const long long now = PerfNow();
    if (ds->recordedFrame == d->frames || (ds->recordedAt && PerfMs(now - ds->recordedAt) < kMinIntervalMs))
    {
        ++ds->nSkipped;
        return false;
    }
    if (p.stateRefusal) why = p.stateRefusal;
    else if (!p.store) why = "depth not stored";
    else if (!RestorableLayout(p.layout, stencil)) why = "layout";
    else if (stencil && p.stencilLayout != p.layout) why = "stencil in another layout";
    if (why) { Refuse(ds, why); return false; }

    VkRect2D area = p.area;
    int32_t x0 = (std::max)(area.offset.x, 0), y0 = (std::max)(area.offset.y, 0);
    int32_t x1 = (std::min)((int32_t)(area.offset.x + (int32_t)area.extent.width), (int32_t)mw);
    int32_t y1 = (std::min)((int32_t)(area.offset.y + (int32_t)area.extent.height), (int32_t)mh);
    if (x1 - x0 < (int32_t)kGridW || y1 - y0 < (int32_t)kGridH) { Refuse(ds, "render area"); return false; }

    DepthSource::View* v = ViewFor(d, *ds, image, sibling, ci, range.baseMipLevel, range.baseArrayLayer);
    if (!v) { Refuse(ds, ds->views.size() >= kViewCap ? "view cache full" : "view"); return false; }
    // The frame's slot (its one reduction).
    const uint32_t frame = d->frames;
    const uint32_t si = frame % kSlots;
    DepthSource::Slot& slot = ds->slots[si];
    if (SlotBusy(d, slot)) { ++ds->nBusy; return false; }
    FreeSlot(d, *ds, slot);
    slot.frame = frame;
    slot.minDepth = p.minDepth;
    slot.maxDepth = p.maxDepth;

    // Calibration rows, on a calibration frame: over the viewport span most of the draws used (the width the clip
    // shift spans; the render area's when no viewport was seen) within the render area, stepped to at most kRowSamples
    // samples, kRows rows over the middle half of the render area's height.
    RowsPush rp = {};
    bool rows = false;
    if (ds->rowsWanted && viewSibling)
    {
        int32_t rx0 = x0, rx1 = x1;
        float vpWidth = (float)area.extent.width;
        if (p.vpWidth > 0.f)
        {
            vpWidth = p.vpWidth;
            rx0 = (std::max)(rx0, (int32_t)ceilf(p.vpX));
            rx1 = (std::min)(rx1, (int32_t)floorf(p.vpX + p.vpWidth));
        }
        const int32_t span = rx1 - rx0, h = y1 - y0;
        const int32_t step = (span + depthcal::kRowSamples - 1) / depthcal::kRowSamples;
        const int32_t stepY = h / (2 * depthcal::kRows);
        if (step > 0 && span / step >= depthcal::kMinRowSamples && stepY > 0)
        {
            rp = { rx0, y0 + h / 4 + stepY / 2, step, stepY, (uint32_t)(span / step), (uint32_t)depthcal::kRows, kRowsBase };
            rows = true;
            ds->rowsWanted = false;
            slot.rows = true;
            slot.rowCount = rp.count;
            slot.rowStep = (uint32_t)step;
            slot.rowVpWidth = vpWidth;
            slot.quantum = ci.format == VK_FORMAT_D16_UNORM || ci.format == VK_FORMAT_D16_UNORM_S8_UINT ? 1.0 / 65535.0
                         : ci.format == VK_FORMAT_X8_D24_UNORM_PACK32 || ci.format == VK_FORMAT_D24_UNORM_S8_UINT ? 1.0 / 16777215.0 : 0.0;
        }
    }

    // Both eyes' images when the rows read the sibling too: the replay left it in the pass's layout as well.
    const VkImageAspectFlags aspects = VK_IMAGE_ASPECT_DEPTH_BIT | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    const bool move = p.layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const uint32_t nImages = rows ? 2 : 1;
    VkImageMemoryBarrier ib[2] = {};
    ib[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    ib[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    ib[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ib[0].oldLayout = p.layout;
    ib[0].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    ib[0].srcQueueFamilyIndex = ib[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib[0].image = image;
    ib[0].subresourceRange = { aspects, range.baseMipLevel, 1, range.baseArrayLayer, 1 };
    ib[1] = ib[0];
    ib[1].image = sibling;
    // The pass's writes (and its final layout transition) before the read; the slot's last reduction (kSlots frames
    // ago, fenced and read since) before this one's writes.
    const VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT };
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                          nImages, ib);
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ds->pipe[v->ms ? 1 : 0]);
    const uint32_t dynOff = (uint32_t)(ds->slotStride * si);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ds->layout, 0, 1, &v->set, 1, &dynOff);
    const ReducePush push = { x0, y0, x1 - x0, y1 - y0, kGridW, kGridH };
    d->CmdPushConstants(cb, ds->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    d->CmdDispatch(cb, kGridW, kGridH, 1);
    if (rows)
    {
        // The same layout and set: only the pipeline and the push constants change. The rows land after the cells.
        d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ds->pipe[v->ms ? 3 : 2]);
        d->CmdPushConstants(cb, ds->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
        d->CmdDispatch(cb, (rp.count + 63) / 64, rp.rows, 1);
    }
    // The cells (and rows) to the host after the fence; the images back to the pass's layout before anything after
    // reads or writes them (the game's own next barrier names its own stages, not these dispatches).
    const VkBufferMemoryBarrier bb = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ds->buf, ds->slotStride * si, ds->slotBytes };
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &bb, 0, nullptr);
    for (VkImageMemoryBarrier& b : ib)
    {
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        b.newLayout = p.layout;
    }
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                          move ? nImages : 0, ib);

    ++slot.recorded;
    ++ds->nRecorded;
    ds->recordedFrame = frame;
    ds->recordedAt = now;
    out->slot = si;
    out->frame = frame;
    out->submitted = false;
    d->depthRecordsOpen.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void DepthSourceSubmitted(DeviceData* d, VkQueue queue, const std::vector<DepthRecord>& recs, const StereoValues& values)
{
    DepthSource* ds = d->depthSource;
    if (!ds) return;
    const uint64_t zRow = d->cameraZRow.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> g(ds->m);
    bool fenced[kSlots] = {};
    for (const DepthRecord& r : recs)
    {
        if (r.slot >= kSlots) continue;
        DepthSource::Slot& s = ds->slots[r.slot];
        // A command buffer submitted again, or one recorded for this slot before it was reused: its dispatch lands
        // in a slot that holds another submission's (or frame's) depth. The slot still takes the fence, so it is not
        // freed under that write.
        if (s.frame == UINT32_MAX) continue;
        if (r.submitted || s.frame != r.frame) s.invalid = true;
        else ++s.submitted;
        if (!s.haveValues) { s.values = values; s.zRow = zRow; s.haveValues = true; }
        // A slot's reduction in more than one submit (the command buffer's own resubmit is void above; a recording
        // split across submits is not). The cells are distances in the left eye, the game's own camera, so they do not
        // depend on the stereo values; the map (the depth row) and the separation the loops take do: a slot whose
        // submits disagree on either is void. The calibration rows depend on the convergence too.
        else
        {
            if (s.zRow != zRow || s.values.sep != values.sep) s.invalid = true;
            if (s.values.conv != values.conv) s.convMoved = true;
        }
        if (fenced[r.slot]) continue;
        fenced[r.slot] = true;
        VkFence f = VK_NULL_HANDLE;
        if (!ds->spareFences.empty()) { f = ds->spareFences.back(); ds->spareFences.pop_back(); }
        else
        {
            VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            if (d->CreateFence(d->device, &fci, nullptr, &f) != VK_SUCCESS) { s.invalid = true; continue; }
        }
        // Signals once everything submitted to this queue so far, the reduction included, has completed.
        VkResult res;
        { const auto ql = FgQueueLock(); res = d->QueueSubmit(queue, 0, nullptr, f); }
        if (res != VK_SUCCESS) { ds->spareFences.push_back(f); s.invalid = true; continue; }
        s.fences.push_back(f);
    }
}

namespace {

// ds.m held. The calibration rows slot `si` holds, fitted (DepthCalibration.h); without a projection row the fit feeds
// the tracker, whose events are logged; with one it is only compared with the row's map (CollectDebugInformation).
void CalibrateFromRows(DeviceData* d, DepthSource& ds, const DepthSource::Slot& s, uint32_t si, bool haveRow, float m22, float m23)
{
    const uint32_t n = (uint32_t)depthcal::kRows * s.rowCount;
    ds.rowL.resize(n);
    ds.rowR.resize(n);
    const float* src = (const float*)(ds.mapped + ds.slotStride * si) + 2 * kRowsBase;
    for (uint32_t i = 0; i < n; ++i) { ds.rowL[i] = src[2 * i]; ds.rowR[i] = src[2 * i + 1]; }
    depthcal::Rows in;
    in.left = ds.rowL.data();
    in.right = ds.rowR.data();
    in.rows = depthcal::kRows;
    in.count = (int)s.rowCount;
    in.K = (double)s.values.sep * s.rowVpWidth / (2.0 * s.rowStep);
    in.convergence = s.values.conv;
    in.minDepth = s.minDepth;
    in.maxDepth = s.maxDepth;
    in.quantum = s.quantum;
    if (Vk().VKViewModelClipZ > 0.f) { in.vmSep = Vk().VKViewModelSep; in.vmConv = Vk().VKViewModelConv; }
    const long long t0 = PerfNow();
    depthcal::FrameResult r;
    depthcal::EstimateFrame(in, !haveRow && ds.tracker.calibrated ? &ds.tracker.map : nullptr, r, ds.scratch);
    const double ms = PerfMs(PerfNow() - t0);
    ++ds.nCal;
    if (r.accepted) ++ds.nCalAccepted;
    else ds.calWhy = r.why;

    if (haveRow)
    {
        if (!gInfo.CollectDebugInformation) return;
        stereo::DepthMap ofDepth, map;
        if (!stereo::DepthMapFromZRow(m22, m23, ofDepth) || !stereo::DepthMapWithDepthRange(ofDepth, s.minDepth, s.maxDepth, map)) return;
        const float rowNear = stereo::NearPlaneInvW(map, s.minDepth, s.maxDepth);
        if (!r.accepted) { Log("[depth] cross-check (frame %u): no calibration from these rows (%s)\n", s.frame, r.why); return; }
        const double pct = rowNear > 0.f ? 100.0 * (rowNear / r.nearInvW - 1.0) : 0.0;   // the near plane's distance, off by
        Log("[depth] cross-check (frame %u): the rows' %s fit puts the near plane at %.4g, the projection row at %.4g (%+.1f%%)%s\n",
            s.frame, depthcal::FitName(r.fit), 1.0 / r.nearInvW, rowNear > 0.f ? 1.0 / rowNear : 0.0, pct,
            fabs(pct) > 100.0 * depthcal::kAgree ? ": DISAGREE" : "");
        return;
    }

    const int ev = depthcal::TrackerUpdate(ds.tracker, r);
    // A failed check is followed up at the calibration rate, not the next routine check's.
    if (ds.tracker.misses) ds.rowsAt = (std::min)(ds.rowsAt, GetTickCount64() + kCalibrateMs);
    if (ev & depthcal::TrackLost)
        Log("[depth] calibration lost (frame %u): %d checks in a row the map did not explain (the last: %.0f of %.0f match weight, "
            "its own %s fit %.0f); recalibrating\n", s.frame, depthcal::kMissesToLose, r.currentInliers, r.votes,
            r.accepted ? depthcal::FitName(r.fit) : "rejected", r.inliers);
    else if ((ev & depthcal::TrackMiss) && gInfo.CollectDebugInformation)
        Log("[depth] check missed (frame %u): the map explains %.0f of %.0f match weight, the frame's own fit %.0f%s%s\n", s.frame,
            r.currentInliers, r.votes, r.inliers, r.accepted ? "" : ", not accepted: ", r.accepted ? "" : r.why);
    if (ev & depthcal::TrackCalibrated)
    {
        const depthcal::Map& m = ds.tracker.map;
        const double va = m.a + m.b * s.minDepth, vb = m.a + m.b * s.maxDepth;
        const double nearInvW = va > vb ? va : vb, farInvW = va > vb ? vb : va;
        char farEnd[32];
        if (farInvW > 1e-6 * nearInvW) snprintf(farEnd, sizeof farEnd, "%.4g", 1.0 / farInvW);
        else snprintf(farEnd, sizeof farEnd, "infinity");
        Log("[depth] calibrated (frame %u): invW = %.6g %+.6g * depth, %s fit, explains %.0f of %.0f match weight (%d unique matches), "
            "near plane %.4g, far end %s, median of %d agreeing fits; e=%.4f c=%.4g, %u x %u samples %u texels apart, %.2f ms\n",
            s.frame, m.a, m.b, depthcal::FitName(ds.tracker.fit), r.inliers, r.votes, r.matches, 1.0 / nearInvW, farEnd,
            ds.tracker.agreeing, s.values.sep, s.values.conv, (unsigned)depthcal::kRows, s.rowCount, s.rowStep, ms);
    }
}

// ds.m held. A finished, valid slot's calibration rows, if it has any. They are fitted with the values its first submit
// drew with, so they count only when every submit into the slot drew with the same (the separation is checked for the
// cells already).
void SlotRows(DeviceData* d, DepthSource& ds, const DepthSource::Slot& s)
{
    if (!s.rows) return;
    if (s.convMoved)
    {
        ++ds.nRowsVoid;
        ds.calWhy = "the slot's submits drew with different convergences";
        return;
    }
    float m22 = 0.f, m23 = 0.f;
    const bool haveRow = UnpackZRow(s.zRow, &m22, &m23);
    CalibrateFromRows(d, ds, s, (uint32_t)(&s - ds.slots), haveRow, m22, m23);
}

} // namespace

void DepthSourcePresent(DeviceData* d)
{
    const StereoValues now = StereoValuesNow(d);
    const uint64_t zRow = d->cameraZRow.load(std::memory_order_relaxed);
    const bool consumer = now.depthAssist != DEPTH_ASSIST_OFF || gInfo.Input.LaserSightEnable;
    const bool want = DepthSourceAllowed(d) && now.active && consumer;
    // Why the game's depth is not read, logged as it changes (the first present logs either).
    {
        const char* idle = !gInfo.DepthAssistDepthBuffer ? "the profile's DepthAssistDepthBuffer is 0"
                         : !d->stereoEnabled ? "stereo is not enabled for this device"
                         : !now.active ? "stereo is off"
                         : !consumer ? "depth assist Off and laser sight off" : nullptr;
        static const char* s_idle = "";
        if (idle != s_idle)
        {
            s_idle = idle;
            if (idle) Log("[depth] idle: %s\n", idle);
            else Log("[depth] active: the scene's depth buffer for the depth assist, %s\n",
                     zRow ? "mapped by the detected projection" : "mapped by calibration from both eyes' depth until a projection is detected");
        }
    }
    static bool s_failed = false;
    if (want && !d->depthSource && !s_failed)
    {
        // The game's queue families that record passes must take a dispatch.
        bool compute = true;
        for (const VkQueueFamilyProperties& f : d->familyProps)
            if ((f.queueFlags & VK_QUEUE_GRAPHICS_BIT) && !(f.queueFlags & VK_QUEUE_COMPUTE_BIT)) compute = false;
        DepthSource* ds = new DepthSource();
        if (compute && CreatePipelines(d, *ds)) d->depthSource = ds;
        else
        {
            DestroyResources(d, *ds);
            delete ds;
            s_failed = true;
            Log("[depth] depth source unavailable (%s): the correlator stays the depth assist's source\n",
                compute ? "resource creation failed" : "a graphics queue family without compute");
        }
    }
    d->depthWanted.store(want && d->depthSource, std::memory_order_release);
    DepthSource* ds = d->depthSource;
    if (!ds) return;

    std::lock_guard<std::mutex> g(ds->m);
    // Calibration frames (see the top): without a projection row to learn the map, with one only as a logged check.
    if (want)
    {
        const char* cannot = !(now.sep != 0.f) ? "the separation is 0" : !(now.conv > 0.f) ? "the convergence is not positive" : "";
        if (!zRow && cannot != ds->cannot)
        {
            if (cannot[0]) Log("[depth] cannot calibrate: %s\n", cannot);
            ds->cannot = cannot;
        }
        const ULONGLONG tick = GetTickCount64();
        if ((!zRow || gInfo.CollectDebugInformation) && !cannot[0] && tick >= ds->rowsAt)
        {
            if (!zRow && !ds->calStarted)
            {
                ds->calStarted = true;
                Log("[depth] calibration started: no projection row, the map is measured from rows of both eyes' depth\n");
            }
            ds->rowsWanted = true;
            ds->rowsAt = tick + (zRow ? kCrossCheckMs : ds->tracker.calibrated && !ds->tracker.misses ? kCheckMs : kCalibrateMs);
        }
    }
    // The scene depth for the next frames: each depth image's draws per present, averaged, and the chosen one kept until
    // another has kSwitchRatio times its average (an emulator that alternates two scene depths, or one whose present
    // splits frames, does not flip the choice every present). A newly seen image starts at the present's count.
    for (DepthSource::Candidate& c : ds->candidates)
    {
        const DepthSource::Tally* t = nullptr;
        for (const DepthSource::Tally& e : ds->tally)
            if (e.image == c.image && e.mip == c.mip && e.layer == c.layer) { t = &e; break; }
        c.draws += kChoiceEma * ((t ? (float)t->draws : 0.f) - c.draws);
        // The best pass: the largest seen, fading, as a present that splits the scene's frame sees only part of it.
        c.bestPass = (std::max)(t ? (float)t->bestPass : 0.f, c.bestPass * (1.f - kChoiceEma));
    }
    for (const DepthSource::Tally& e : ds->tally)
    {
        bool known = false;
        for (const DepthSource::Candidate& c : ds->candidates)
            known |= e.image == c.image && e.mip == c.mip && e.layer == c.layer;
        if (!known && ds->candidates.size() < 64) ds->candidates.push_back({ e.image, e.mip, e.layer, (float)e.draws, (float)e.bestPass });
    }
    ds->tally.clear();
    for (size_t i = 0; i < ds->candidates.size();)
        if (ds->candidates[i].draws < 1.f) ds->candidates.erase(ds->candidates.begin() + i);
        else ++i;
    const DepthSource::Candidate* best = nullptr;
    const DepthSource::Candidate* current = nullptr;
    for (const DepthSource::Candidate& c : ds->candidates)
    {
        if (c.draws < (float)kMinSceneDraws) continue;
        if (!best || c.draws > best->draws) best = &c;
        if (c.image == ds->chosen && c.mip == ds->chosenMip && c.layer == ds->chosenLayer) current = &c;
    }
    const DepthSource::Candidate* next = current && !(best->draws > kSwitchRatio * current->draws) ? current : best;
    if (next)
    {
        if (next != current)
            Log("[depth] frame %u: scene depth %p mip %u layer %u (%.0f draws a present, best pass %.0f)\n", d->frames,
                (void*)next->image, next->mip, next->layer, next->draws, next->bestPass);
        ds->chosen = next->image; ds->chosenMip = next->mip; ds->chosenLayer = next->layer;
        ds->chosenPass = (unsigned)(next->bestPass + 0.5f);
    }
    else ds->chosen = VK_NULL_HANDLE;

    // The newest slot whose every fence has signalled.
    DepthSource::Slot* ready = nullptr;
    for (DepthSource::Slot& s : ds->slots)
    {
        if (s.frame == UINT32_MAX) continue;
        if (s.fences.empty())
        {
            if (!SlotBusy(d, s)) FreeSlot(d, *ds, s);
            continue;
        }
        // A reduction recorded for this slot but not yet submitted would still write it.
        if (s.recorded > s.submitted && d->frames - s.frame < kSlots / 2) continue;
        bool done = true;
        for (VkFence f : s.fences) if (d->WaitForFences(d->device, 1, &f, VK_TRUE, 0) != VK_SUCCESS) { done = false; break; }
        if (!done) continue;
        if (s.invalid || !s.haveValues) { ++ds->nVoid; FreeSlot(d, *ds, s); continue; }
        // Only the newest slot's cells are read, but every slot's calibration rows are: one older than the newest
        // (the game had several frames in flight) is fitted before it is freed.
        if (ready && ready->frame - s.frame < 0x80000000u) { SlotRows(d, *ds, s); FreeSlot(d, *ds, s); continue; }   // an older one
        if (ready) { SlotRows(d, *ds, *ready); FreeSlot(d, *ds, *ready); }
        ready = &s;
    }

    // Logged whether or not a slot is read this present: a window of refusals reads nothing. Not every present comes
    // here (FgNewFrame), so the window ends at the first one past it.
    if (gInfo.CollectDebugInformation && d->frames - ds->logAt < 0x80000000u)
    {
        ds->logAt = d->frames + 600;
        char mapState[160];
        if (zRow) snprintf(mapState, sizeof mapState, "projection row");
        else if (ds->tracker.calibrated)
            snprintf(mapState, sizeof mapState, "calibrated (invW = %.4g %+.4g * depth, %s fit)", ds->tracker.map.a,
                     ds->tracker.map.b, depthcal::FitName(ds->tracker.fit));
        else snprintf(mapState, sizeof mapState, "none yet (uncalibrated%s%s)", ds->cannot[0] ? ": " : "", ds->cannot);
        Log("[depth %u] recorded %u (passes past one a frame or 30 a second: %u), read %u, void %u, ring full %u, no map %u; "
            "scene depth %p (best pass %u draws)%s%s; map: %s; calibration frames %u, accepted %u, void %u%s%s\n", d->frames,
            ds->nRecorded, ds->nSkipped, ds->nRead, ds->nVoid, ds->nBusy, ds->nUnmapped, (void*)ds->chosen, ds->chosenPass,
            ds->lastRefusal[0] ? ", last refusal: " : "", ds->lastRefusal, mapState, ds->nCal, ds->nCalAccepted, ds->nRowsVoid,
            ds->calWhy[0] ? ", last not accepted: " : "", ds->calWhy);
        ds->nRecorded = ds->nRead = ds->nVoid = ds->nBusy = ds->nUnmapped = ds->nSkipped = 0;
        ds->nCal = ds->nCalAccepted = ds->nRowsVoid = 0;
        ds->lastRefusal = "";
        ds->calWhy = "";
    }
    if (!ready) return;

    // Its rows first, so a map they complete maps its cells.
    SlotRows(d, *ds, *ready);
    float m22 = 0.f, m23 = 0.f;
    const bool haveRow = UnpackZRow(ready->zRow, &m22, &m23);
    stereo::DepthMap ofDepth, map;
    int kind = DepthMapNone;
    if (haveRow)
    {
        if (stereo::DepthMapFromZRow(m22, m23, ofDepth) && stereo::DepthMapWithDepthRange(ofDepth, ready->minDepth, ready->maxDepth, map))
            kind = DepthMapRow;
    }
    else if (ds->tracker.calibrated)
    {
        // Measured for stored depth itself: no depth range to compose.
        map.a = (float)ds->tracker.map.a;
        map.b = (float)ds->tracker.map.b;
        kind = DepthMapCalibrated;
    }
    if (kind != DepthMapNone)
    {
        DepthGridSample& out = ds->latest;
        const float* src = (const float*)(ds->mapped + ds->slotStride * (VkDeviceSize)(ready - ds->slots));
        for (uint32_t i = 0; i < kGridW * kGridH; ++i)
        {
            const float mn = src[2 * i], mx = src[2 * i + 1];
            float v = 0.f;   // a cell with no pixel: nothing nearer than the sky
            if (mx >= mn)
            {
                v = (std::max)(stereo::DepthToInvW(map, mn), stereo::DepthToInvW(map, mx));
                if (!stereo::StereoIsFinite(v) || v < 0.f) v = 0.f;   // behind the camera or past the far plane
            }
            out.cells[i] = v;
        }
        // Cleared depth is the far end of the viewport's range: the smaller invW of its two ends.
        const float a = stereo::DepthToInvW(map, ready->minDepth), b = stereo::DepthToInvW(map, ready->maxDepth);
        out.skyInvW = stereo::SkyInvW(map, a < b ? ready->minDepth : ready->maxDepth);
        out.mapA = map.a;
        out.mapB = map.b;
        out.minDepth = ready->minDepth;
        out.maxDepth = ready->maxDepth;
        out.mapKind = kind;
        out.values = ready->values;
        out.frame = ready->frame;
        out.seq = ++ds->seq;
        ++ds->nRead;
    }
    else if (haveRow) ++ds->nVoid;
    else ++ds->nUnmapped;   // no projection and no calibrated map yet: the correlator stays the source
    FreeSlot(d, *ds, *ready);
}

bool DepthSourceLatest(DeviceData* d, uint64_t afterSeq, DepthGridSample* out)
{
    DepthSource* ds = d->depthSource;
    if (!ds) return false;
    std::lock_guard<std::mutex> g(ds->m);
    if (ds->latest.seq <= afterSeq) return false;
    *out = ds->latest;
    return true;
}

// The game destroys an image only once its work is done, and that work holds every reduction of it.
void DepthSourceForgetImage(DeviceData* d, VkImage image)
{
    DepthSource* ds = d->depthSource;
    if (!ds) return;
    std::lock_guard<std::mutex> g(ds->m);
    for (size_t i = 0; i < ds->views.size();)
    {
        DepthSource::View& v = ds->views[i];
        if (v.image != image) { ++i; continue; }
        d->FreeDescriptorSets(d->device, ds->pool, 1, &v.set);
        d->DestroyImageView(d->device, v.view, nullptr);
        d->DestroyImageView(d->device, v.right, nullptr);
        ds->views.erase(ds->views.begin() + i);
    }
    if (ds->chosen == image) ds->chosen = VK_NULL_HANDLE;
    for (size_t i = 0; i < ds->tally.size();)
        if (ds->tally[i].image == image) ds->tally.erase(ds->tally.begin() + i);
        else ++i;
    for (size_t i = 0; i < ds->candidates.size();)
        if (ds->candidates[i].image == image) ds->candidates.erase(ds->candidates.begin() + i);
        else ++i;
}

// After the device is idle.
void DepthSourceDestroy(DeviceData* d)
{
    DepthSource* ds = d->depthSource;
    if (!ds) return;
    d->depthWanted.store(false);
    DestroyResources(d, *ds);
    delete ds;
    d->depthSource = nullptr;
}

}} // namespace wiz3d::vk

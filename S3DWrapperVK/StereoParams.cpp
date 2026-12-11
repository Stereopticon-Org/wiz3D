/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// The stereo parameter sets the patched shaders read at kStereoSet: left { sep 0, conv }, right { sep, conv }, plus
// the variants below; host-coherent, written by the CPU at init and afterwards in each graphics queue's own timeline,
// ahead of its first submit after the values change (StereoParamsFlush).

#include "Layer.h"
#include <string>
#include "FamilyVK.h"
#include "../S3DAPI/GlobalData.h"
#include "../S3DAPI/KeyboardHook.h"
#include "../S3DAPI/ReadData.h"

namespace wiz3d { namespace vk {

namespace {

const unsigned kMinSceneDraws = 16;      // a depth image with fewer stereo draws in a present is no scene
// Presents since a queue's last frame start while its changes still wait for one: a game rendering at a quarter of its
// present rate (an emulator at 15 frames a second) presents four times a frame.
const uint32_t kFrameStartHold = 16;

// stereoValuesLock held: the values draws see now: the shift the stereo buffer holds (separation, convergence and the
// eye offset with the P00 it was made with), the other members this frame's.
StereoValues Drawn(const DeviceData* d)
{
    StereoValues v = d->stereoNow;
    if (!d->stereoGpuWrites) return v;
    const StereoValues& b = d->stereoBufferValues;
    v.sep = b.sep; v.conv = b.conv; v.p00 = b.p00; v.eye = b.eye;
    return v;
}

void AppendDepthName(std::string& out, uint64_t image, uint32_t w, uint32_t h)
{
    char b[64];
    snprintf(b, sizeof(b), "%ux%u #%05X", w, h, (unsigned)(image & 0xFFFFF));
    out += b;
}

// A trace run (CollectDebugInformation): this many presents of every submit's depth events, at kTraceFirst presents
// after the first event and each kTraceEvery after (kTraceRuns in all), and once more after a split is counted.
const uint32_t kTracePresents = 3, kTraceFirst = 300, kTraceEvery = 1800, kTraceRuns = 2, kTraceSplitRuns = 1;
// The rule in force is logged as it changes: the first kRuleLogs changes always (a game settles on one within them),
// kRuleLogsDebug in all with CollectDebugInformation (an emulator that reuses its depth images flips between proven
// and wait for a few frames at every scene change).
const int kRuleLogs = 6, kRuleLogsDebug = 48;
const uint32_t kStartStatsEvery = 300;      // presents between the [stereo N] lines

} // namespace

uint32_t FindMemoryType(DeviceData* d, uint32_t typeBits, VkMemoryPropertyFlags want, uint32_t preferred)
{
    if (preferred < d->memProps.memoryTypeCount && (typeBits & (1u << preferred)) &&
        (d->memProps.memoryTypes[preferred].propertyFlags & want) == want)
        return preferred;
    for (uint32_t i = 0; i < d->memProps.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) && (d->memProps.memoryTypes[i].propertyFlags & want) == want)
            return i;
    return UINT32_MAX;
}

bool StereoParamsInit(DeviceData* d)
{
    // Binding 1: the camera-window hit counter, present only when the game lets fragments write.
    const bool counters = Vk().VKFsCameraWindows && d->fragmentAtomics;
    VkDescriptorSetLayoutBinding b[2] = {};
    b[0].binding = 0;
    b[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    b[0].descriptorCount = 1;
    b[0].stageFlags = VK_SHADER_STAGE_ALL;
    b[1].binding = 1;
    b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[1].descriptorCount = 1;
    b[1].stageFlags = VK_SHADER_STAGE_ALL;   // the sprite VS reads the camera's row 3 the light shaders store
    VkDescriptorSetLayoutCreateInfo lci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    lci.bindingCount = counters ? 2 : 1;
    lci.pBindings = b;
    if (d->CreateDescriptorSetLayout(d->device, &lci, nullptr, &d->stereoSetLayout) != VK_SUCCESS) return false;
    lci.bindingCount = 0;
    if (d->CreateDescriptorSetLayout(d->device, &lci, nullptr, &d->emptySetLayout) != VK_SUCCESS) return false;

    // Third set: the right eye with no vertex shift, for pinned draws that still reconstruct (fsSep kept). widthSets: a
    // pair per viewport width after those three (StereoSetForWidth). The last: at infinity (conv 0), for far-plane draws.
    const uint32_t setCount = (Traits().widthSets ? 3 + 2 * DeviceData::kWidthSets : 3) + 1;
    VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, setCount }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, setCount } };
    VkDescriptorPoolCreateInfo pci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    pci.maxSets = setCount;
    pci.poolSizeCount = counters ? 2 : 1;
    pci.pPoolSizes = ps;
    if (d->CreateDescriptorPool(d->device, &pci, nullptr, &d->stereoPool) != VK_SUCCESS) return false;

    std::vector<VkDescriptorSetLayout> layouts(setCount, d->stereoSetLayout);
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = d->stereoPool;
    ai.descriptorSetCount = setCount;
    ai.pSetLayouts = layouts.data();
    std::vector<VkDescriptorSet> sets(setCount);
    if (d->AllocateDescriptorSets(d->device, &ai, sets.data()) != VK_SUCCESS) return false;
    d->stereoSetLeft = sets[0];
    d->stereoSetRight = sets[1];
    d->stereoSetRightNoShift = sets[2];
    d->stereoSetRightFar = sets[setCount - 1];
    for (uint32_t i = 0; i + 4 < setCount; i += 2)
    {
        d->stereoWidthRight[i / 2] = sets[3 + i];
        d->stereoWidthNoShift[i / 2] = sets[4 + i];
    }

    d->stereoStride = d->props.limits.minUniformBufferOffsetAlignment;
    if (d->stereoStride < 32) d->stereoStride = 32;
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.size = d->stereoStride * setCount;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;   // StereoParamsFlush
    // Written by each graphics queue's flush and read by the patched shaders of every family the game made queues in
    // (async compute among them): concurrent across those, so no family's reads see contents an ownership it never
    // acquired leaves undefined.
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (d->createdFamilies.size() > 1)
    {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = (uint32_t)d->createdFamilies.size();
        bci.pQueueFamilyIndices = d->createdFamilies.data();
    }
    if (d->CreateBuffer(d->device, &bci, nullptr, &d->stereoBuffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, d->stereoBuffer, &req);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, UINT32_MAX);
    if (mai.memoryTypeIndex == UINT32_MAX) return false;
    if (d->AllocateMemory(d->device, &mai, nullptr, &d->stereoMemory) != VK_SUCCESS) return false;
    if (d->BindBufferMemory(d->device, d->stereoBuffer, d->stereoMemory, 0) != VK_SUCCESS) return false;
    void* p = nullptr;
    if (d->MapMemory(d->device, d->stereoMemory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
    { Log("[stereo] MapMemory on the stereo-params UBO failed; eye shifts will stay zero\n"); return false; }
    d->stereoMapped = (float*)p;
    memset(p, 0, (size_t)bci.size);

    std::vector<VkDescriptorBufferInfo> bi(setCount);
    std::vector<VkWriteDescriptorSet> w(setCount);
    for (uint32_t i = 0; i < setCount; ++i)
    {
        bi[i] = { d->stereoBuffer, d->stereoStride * i, 32 };
        w[i] = {};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = sets[i];
        w[i].dstBinding = 0;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    d->UpdateDescriptorSets(d->device, setCount, w.data(), 0, nullptr);
    if (counters)
    {
        VkBufferCreateInfo cci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        cci.size = 64;
        cci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (d->CreateBuffer(d->device, &cci, nullptr, &d->camCounterBuffer) != VK_SUCCESS) return false;
        VkMemoryRequirements creq;
        d->GetBufferMemoryRequirements(d->device, d->camCounterBuffer, &creq);
        VkMemoryAllocateInfo cai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        cai.allocationSize = creq.size;
        cai.memoryTypeIndex = FindMemoryType(d, creq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, UINT32_MAX);
        if (cai.memoryTypeIndex == UINT32_MAX) return false;
        if (d->AllocateMemory(d->device, &cai, nullptr, &d->camCounterMemory) != VK_SUCCESS) return false;
        if (d->BindBufferMemory(d->device, d->camCounterBuffer, d->camCounterMemory, 0) != VK_SUCCESS) return false;
        void* cp = nullptr;
        if (d->MapMemory(d->device, d->camCounterMemory, 0, VK_WHOLE_SIZE, 0, &cp) != VK_SUCCESS)
        { Log("[stereo] MapMemory on the FS-camera counter buffer failed; the counter will stay cold\n"); return false; }
        d->camCounters = (uint32_t*)cp;
        memset(cp, 0, 64);
        const VkDescriptorBufferInfo cbi = { d->camCounterBuffer, 0, 64 };
        std::vector<VkWriteDescriptorSet> cw(setCount);
        for (uint32_t i = 0; i < setCount; ++i)
        {
            cw[i] = {};
            cw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            cw[i].dstSet = sets[i];
            cw[i].dstBinding = 1;
            cw[i].descriptorCount = 1;
            cw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            cw[i].pBufferInfo = &cbi;
        }
        d->UpdateDescriptorSets(d->device, setCount, cw.data(), 0, nullptr);
    }
    d->lastSep = -1.f;
    StereoParamsUpdate(d);
    d->stereoGpuWrites = true;
    Log("StereoParams: set layout=%p sets L=%p R=%p stride=%llu maxBoundSets=%u\n",
        (void*)d->stereoSetLayout, (void*)d->stereoSetLeft, (void*)d->stereoSetRight,
        (unsigned long long)d->stereoStride, d->props.limits.maxBoundDescriptorSets);
    return true;
}

// A right-eye set whose member 5 holds half this viewport's width. Past kWidthSets widths the plain set stays,
// and those shaders keep the left's screen position.
VkDescriptorSet StereoSetForWidth(DeviceData* d, VkDescriptorSet set, uint32_t width)
{
    if (!width || !d->stereoWidthRight[0]) return set;
    const bool right = set == d->stereoSetRight;
    if (!right && set != d->stereoSetRightNoShift) return set;
    std::lock_guard<std::mutex> g(d->stereoWidthLock);
    uint32_t i = 0;
    while (i < d->stereoWidthCount && d->stereoWidths[i] != width) ++i;
    if (i == DeviceData::kWidthSets)
    {
        static std::atomic<int> s_full{4};
        if (s_full.fetch_sub(1) > 0) Log("[rsxpos] no set left for viewport width %u: its positions stay at the left's\n", width);
        return set;
    }
    if (i == d->stereoWidthCount)
    {
        d->stereoWidths[d->stereoWidthCount++] = width;
        const float half = width * 0.5f;
        memcpy((char*)d->stereoMapped + d->stereoStride * (3 + 2 * i) + 5 * sizeof(float), &half, sizeof(half));
        memcpy((char*)d->stereoMapped + d->stereoStride * (4 + 2 * i) + 5 * sizeof(float), &half, sizeof(half));
        Log("[rsxpos] viewport width %u takes right-eye sets %u\n", width, i);
    }
    return right ? d->stereoWidthRight[i] : d->stereoWidthNoShift[i];
}

void StereoParamsDestroy(DeviceData* d)
{
    for (DeviceData::RcbStash& e : d->rcbStashes)
    {
        for (int k = 0; k < DeviceData::RcbStash::kSlots; ++k)
        {
            if (e.img[k]) d->DestroyImage(d->device, e.img[k], nullptr);
            if (e.mem[k]) d->FreeMemory(d->device, e.mem[k], nullptr);
        }
        if (e.mid) d->DestroyImage(d->device, e.mid, nullptr);
        if (e.midMem) d->FreeMemory(d->device, e.midMem, nullptr);
        if (e.low) d->DestroyImage(d->device, e.low, nullptr);
        if (e.lowMem) d->FreeMemory(d->device, e.lowMem, nullptr);
        if (e.probeMap) d->UnmapMemory(d->device, e.probeMem);
        if (e.probeBuf) d->DestroyBuffer(d->device, e.probeBuf, nullptr);
        if (e.probeMem) d->FreeMemory(d->device, e.probeMem, nullptr);
    }
    d->rcbStashes.clear();
    if (d->camCounters) { d->UnmapMemory(d->device, d->camCounterMemory); d->camCounters = nullptr; }
    if (d->camCounterBuffer) d->DestroyBuffer(d->device, d->camCounterBuffer, nullptr);
    if (d->camCounterMemory) d->FreeMemory(d->device, d->camCounterMemory, nullptr);
    d->camCounterBuffer = VK_NULL_HANDLE; d->camCounterMemory = VK_NULL_HANDLE;
    if (d->stereoMapped) { d->UnmapMemory(d->device, d->stereoMemory); d->stereoMapped = nullptr; }
    if (d->stereoBuffer) d->DestroyBuffer(d->device, d->stereoBuffer, nullptr);
    if (d->stereoMemory) d->FreeMemory(d->device, d->stereoMemory, nullptr);
    if (d->stereoPool) d->DestroyDescriptorPool(d->device, d->stereoPool, nullptr);
    if (d->stereoSetLayout) d->DestroyDescriptorSetLayout(d->device, d->stereoSetLayout, nullptr);
    if (d->emptySetLayout) d->DestroyDescriptorSetLayout(d->device, d->emptySetLayout, nullptr);
    d->stereoBuffer = VK_NULL_HANDLE; d->stereoMemory = VK_NULL_HANDLE; d->stereoPool = VK_NULL_HANDLE;
    d->stereoSetLayout = VK_NULL_HANDLE; d->emptySetLayout = VK_NULL_HANDLE;
}

StereoValues StereoValuesNow(DeviceData* d)
{
    std::lock_guard<std::mutex> g(d->stereoValuesLock);
    return d->stereoNow;
}

StereoValues StereoValuesPresented(DeviceData* d)
{
    std::lock_guard<std::mutex> g(d->stereoValuesLock);
    return d->stereoPresented;
}

void StereoNoteSceneDraws(DeviceData* d, VkImage depth, unsigned draws)
{
    std::lock_guard<std::mutex> g(d->frameStartLock);
    for (DeviceData::SceneDraws& e : d->sceneDraws)
        if (e.image == depth) { e.draws += draws; return; }
    if (d->sceneDraws.size() < 64) d->sceneDraws.push_back({ depth, draws });
}

void StereoForgetImage(DeviceData* d, VkImage image)
{
    std::lock_guard<std::mutex> g(d->frameStartLock);
    for (VkImage& s : d->sceneDepths) if (s == image) s = VK_NULL_HANDLE;
    d->frameStarts.Forget((uint64_t)image);
    for (size_t i = 0; i < d->sceneDraws.size();)
        if (d->sceneDraws[i].image == image) d->sceneDraws.erase(d->sceneDraws.begin() + i);
        else ++i;
}

// The forward model x_clip += sep * (w - conv): sep is the right eye's clip separation e, the same in every draw
// whatever its projection, and conv the w of zero shift. eye is the right camera's view-space offset e * c / P00 for
// the patches that rebuild positions, with P00 the camera the constants path found, VKSeparationScale until then.
void StereoParamsUpdate(DeviceData* d)
{
    if (!d->stereoMapped) return;
    // The scene's depth this present: the doubled depth image with the most stereo draws (StereoParamsFlush).
    {
        std::lock_guard<std::mutex> g(d->frameStartLock);
        const DeviceData::SceneDraws* best = nullptr;
        for (const DeviceData::SceneDraws& e : d->sceneDraws)
            if (e.draws >= kMinSceneDraws && (!best || e.draws > best->draws)) best = &e;
        d->sceneDepths[d->sceneDepthNext++ % DeviceData::kSceneDepths] = best ? best->image : VK_NULL_HANDLE;
        d->sceneDraws.clear();
        // Frame starts (StereoParamsFlush), with CollectDebugInformation: what the changes went ahead of, every
        // kStartStatsEvery presents while there is something to say, and the trace runs.
        if (d->startTraceLeft)
        {
            Log("[stereo trace %u] present (thread %lu)\n", d->frames, (unsigned long)GetCurrentThreadId());
            --d->startTraceLeft;
        }
        else if (gInfo.CollectDebugInformation && d->startTraceAt && d->frames >= d->startTraceAt)
        {
            d->startTraceLeft = kTracePresents;
            d->startTraceAt = ++d->startTraceRuns < kTraceRuns ? d->frames + kTraceEvery : 0;
        }
        if (d->frames - d->startStatsAt >= kStartStatsEvery)
        {
            d->startStatsAt = d->frames;
            const FrameStarts::Stats st = d->frameStarts.TakeStats();
            if (gInfo.CollectDebugInformation && (st.writes || st.realSplits || st.oldSplits))
            {
                std::string line;
                unsigned listed = 0;
                for (const auto& kv : d->frameStarts.Tracks())
                {
                    const FrameStarts::Track& t = kv.second;
                    if (!t.mark || d->frames - t.markFrame > kStartStatsEvery || listed >= 8) continue;
                    ++listed;
                    line += line.empty() ? "" : "; ";
                    AppendDepthName(line, kv.first, t.w, t.h);
                    char b[96];
                    if (t.clean >= FrameStarts::kCleanCycles) snprintf(b, sizeof(b), " proven (%u clean of %u, %u draws)", t.clean, t.cycles, t.ownPeak);
                    else snprintf(b, sizeof(b), " not proven (%u clean of %u, %u draws), last split: %u draws on ", t.clean, t.cycles, t.ownPeak, t.splitDraws);
                    line += b;
                    if (t.clean < FrameStarts::kCleanCycles) AppendDepthName(line, t.splitImage, t.splitW, t.splitH);
                }
                std::string split;
                if (st.realSplits)
                {
                    char b[64];
                    snprintf(b, sizeof(b), " (last: %u draws on ", st.splitDraws);
                    split = b;
                    AppendDepthName(split, st.splitImage, st.splitW, st.splitH);
                    split += ")";
                }
                Log("[stereo %u] value changes %u: ahead of a proven frame start %u, of a scene-depth clear %u, of a first submit %u; "
                    "depth buffers split by a change %u%s, never-cleared ones %u; clears: %s\n", d->frames, st.writes,
                    d->startWrites[2], d->startWrites[1], d->startWrites[0], st.realSplits, split.c_str(), st.oldSplits,
                    line.empty() ? "none" : line.c_str());
                // A split is what shows as a flash: the submits around the next ones.
                if (st.realSplits && !d->startTraceLeft && d->startSplitTraces < kTraceSplitRuns)
                {
                    ++d->startSplitTraces;
                    d->startTraceLeft = kTracePresents;
                }
            }
            d->startWrites[0] = d->startWrites[1] = d->startWrites[2] = d->startWrites[3] = 0;
        }
    }
    // One snapshot of what the hotkey thread writes, for this present.
    gKbdHook.m_Access.Enter();
    DataInput now = gInfo.Input;
    const stereo::StereoFrame frame = stereo::Snapshot(stereo::EyeRightOnly);
    gKbdHook.m_Access.Leave();
    StereoValues v;
    v.sep = frame.eyeSepRight;
    v.conv = frame.convergence;
    v.convManual = frame.convergenceManual;
    v.budget = frame.budget;
    v.depthAssist = frame.depthAssist;
    v.active = frame.active;
    const float cameraP00 = d->cameraP11.load(std::memory_order_relaxed);
    v.p00 = cameraP00 > 0.f ? cameraP00 : (Vk().VKSeparationScale > 0.f ? Vk().VKSeparationScale : 0.f);
    v.eye = v.Eye(v.p00);
    {
        std::lock_guard<std::mutex> g(d->stereoValuesLock);
        d->stereoPresented = Drawn(d);
        d->stereoNow = v;
    }
    const float sep = v.sep, conv = v.conv, eye = v.eye;
    // DX11's PersistSettings: a changed input is written to UserProfile.xml five seconds after its last change, so a
    // game that is killed or crashes keeps it too.
    static DataInput s_saved = now;
    static ULONGLONG s_writeAt = 0;
    const ULONGLONG tick = GetTickCount64();
    if (s_saved.IsChanged(now))
    {
        s_saved = now;
        s_writeAt = tick + 5000;
    }
    else if (s_writeAt && tick >= s_writeAt)
    {
        s_writeAt = 0;
        WriteInputData(&s_saved);
        Log("StereoParams: saved Separation=%.4f Convergence=%.4f to UserProfile.xml\n", s_saved.Separation,
            s_saved.GetActivePreset()->Convergence);
    }
    if (sep == d->lastSep && conv == d->lastConv && eye == d->lastEye) return;
    d->lastSep = sep;
    d->lastConv = conv;
    d->lastEye = eye;
    // VKNearClamp: everything nearer than wMin (a fraction of conv) gets wMin's parallax, so a first-person weapon
    // centimetres from the eye stops diverging while the world is untouched. A convergence behind the eye has none.
    const float wMin = (Vk().VKNearClamp > 0.f && conv > 0.f) ? Vk().VKNearClamp * conv : 0.f;
    // [3] eye: the right camera's view-space offset. [4] fsSep: the clip separation the depth and colour being read were
    // drawn with, e, which pinned full-screen quads (member 0 = 0) still read; the fragment and compute patches apply it
    // in the same forward form, fsSep * (w - conv), so their screen positions agree with the draws'.
    const float left[5] = { 0.f, conv, wMin, 0.f, 0.f };
    const float right[5] = { sep, conv, wMin, eye, sep };
    const float rightNoShift[5] = { 0.f, conv, wMin, eye, sep };
    // The far set, last: the right eye with conv 0, so x moves sep * w (the far field) at any w.
    const float rightFar[5] = { sep, 0.f, 0.f, eye, sep };
    std::vector<DeviceData::StereoBlockWrite> writes;
    auto block = [&](uint32_t set, const float* v)
    {
        DeviceData::StereoBlockWrite w;
        w.offset = (uint32_t)(d->stereoStride * set);
        memcpy(w.v, v, sizeof(w.v));
        writes.push_back(w);
    };
    block(0, left);
    block(1, right);
    block(2, rightNoShift);
    for (uint32_t i = 0; d->stereoWidthRight[0] && i < DeviceData::kWidthSets; ++i)
    {
        block(3 + 2 * i, right);
        block(4 + 2 * i, rightNoShift);
    }
    block(d->stereoWidthRight[0] ? 3 + 2 * DeviceData::kWidthSets : 3, rightFar);
    if (!d->stereoGpuWrites)
    {
        // Init: nothing has been submitted yet, so the CPU writes it.
        for (const DeviceData::StereoBlockWrite& w : writes) memcpy((char*)d->stereoMapped + w.offset, w.v, sizeof(w.v));
        std::lock_guard<std::mutex> g(d->stereoValuesLock);
        d->stereoBufferValues = v;
    }
    else
    {
        std::lock_guard<std::mutex> g(d->stereoValuesLock);
        d->stereoWrites.swap(writes);
        d->stereoGenValues = v;
        ++d->stereoGen;
    }
    // A depth assist can move conv every frame: that alone is logged once a second.
    static float s_loggedSep = -1.f, s_loggedManual = 0.f, s_loggedP00 = 0.f;
    static ULONGLONG s_logAt = 0;
    if (sep != s_loggedSep || v.convManual != s_loggedManual || v.p00 != s_loggedP00 || tick >= s_logAt)
    {
        s_loggedSep = sep; s_loggedManual = v.convManual; s_loggedP00 = v.p00;
        s_logAt = tick + 1000;
        const unsigned held = d->stereoHeldSubmits.exchange(0, std::memory_order_relaxed);
        Log("StereoParams: sep=%.6f conv=%.4f wMin=%.4f eye=%.4f (separation=%.4f convergence=%.4f p00=%.4f%s active=%d) "
            "submits held for a frame start %u\n", sep, conv, wMin, eye, frame.separation, frame.convergenceManual, v.p00,
            cameraP00 > 0.f ? "" : " stand-in", (int)v.active, held);
    }
}

// The stereo set's values (the right eye's shift) may change only between frames. A frame rasterises the right eye's
// geometry more than once (a depth prepass and the pass that tests EQUAL against it, a pass and the screen-space
// reads of its depth): a convergence that moves between them moves the right eye's second raster against its first,
// and near geometry fails the depth test in stripes and whole silhouettes, which the deferred passes after it show as
// sky (the left eye never shifts). A depth assist moves convergence a little every frame while it follows the scene.
// A CPU write at present lands while earlier frames still execute, so the buffer is written in the GPU's timeline: a
// vkCmdUpdateBuffer submitted ahead of a graphics queue's submit, ordered after the shader reads that queue was given
// before and before everything after (a settled assist publishes the same value bit for bit, so nothing is submitted:
// TestsPack\VkStereoPathTest, 11). Each such write waits for the queue's earlier shader work, which is the cost while
// the values move.
//
// Which submit: one that starts a frame. A present ends the frame it shows, but a game that presents from another
// thread (Eden's presenter) or records ahead has submitted the next frame's first part before the present and submits
// the rest after it, so the first submit after a present can be the middle of a frame. FrameStarts.h's rules, the
// first that applies (logged as it changes):
//   proven   a submit that clears a doubled depth image whole, ahead of its own draws on it, where the frames before
//            showed that nothing drawn after that clear tests against depth drawn before it. While such a clear is
//            seen (within FrameStarts::kLivePresents presents) a change waits for the next.
//   wait     none is proven yet, for FrameStarts::kProofWait presents: no change.
//   scene    nothing was proven in that time (a game whose clears all split something): a submit that clears the
//            scene's depth (the doubled depth image with the most stereo draws in one of the last kSceneDepths
//            presents), anywhere in it; while seen (kFrameStartHold presents) a change waits for the next.
//   none     no 3D, a game that never clears its depth in a way seen here: ahead of a queue's first submit after the
//            present that changed the values.
// The queues share the buffer, so a start on any queue counts. A queue without graphics (async compute) is not written
// for: its work reads what a graphics queue last wrote, unordered with that write (no semaphore joins the queues), so
// a dispatch running across another queue's write may read the frame before's values or the new ones. *written: the
// values the buffer holds for the submit (Drawn), which ConstantsSubmit patches the submit's matrices with too and the
// depth calibration fits a frame's rows with (a present on another thread may have moved on from them by the time the
// submit returns).
//
// hold: the buffer keeps what it holds. Returns whether the values changed ahead of this submit.
static bool WriteStereoBuffer(DeviceData* d, VkQueue queue, bool hold, StereoValues* written)
{
    // What the submit's reads see when nothing is written now.
    auto previous = [&]()
    {
        if (!written) return;
        std::lock_guard<std::mutex> g(d->stereoValuesLock);
        *written = Drawn(d);
    };
    std::vector<DeviceData::StereoBlockWrite> writes;
    StereoValues values;
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> g(d->stereoValuesLock);
        auto it = d->stereoFlushed.find(queue);
        if (!d->stereoGen || (it != d->stereoFlushed.end() && it->second == d->stereoGen)) { if (written) *written = Drawn(d); return false; }
        // The buffer keeps what it holds until the next frame start.
        if (hold)
        {
            if (written) *written = Drawn(d);
            d->stereoHeldSubmits.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        gen = d->stereoGen;
        writes = d->stereoWrites;
        values = d->stereoGenValues;
    }
    uint32_t family = UINT32_MAX;
    bool graphics = false;
    {
        std::shared_lock<std::shared_mutex> g(d->lock);
        auto q = d->queueFamilies.find(queue);
        if (q != d->queueFamilies.end())
        {
            family = q->second;
            graphics = family >= d->familyProps.size() || (d->familyProps[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        }
    }
    if (!graphics) { previous(); return false; }
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    if (!AcquireXfer(d, family, &cb, &fence)) { previous(); return false; }
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult r = d->BeginCommandBuffer(cb, &bi);
    if (r == VK_SUCCESS)
    {
        // Every earlier read of a block finishes before it is overwritten: the stages that read it are the patched
        // shaders, and a source stage takes in the stages logically before it, so FRAGMENT_SHADER stands for every
        // vertex, tessellation, geometry, task and mesh stage too; and earlier transfers, an earlier flush's write of
        // the same block among them, finish before this one writes. Colour and depth output and presents of earlier
        // work are not waited for. The writes are visible to every later read.
        const bool compute = family >= d->familyProps.size() || (d->familyProps[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | (compute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0);
        const VkMemoryBarrier waw = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT };
        d->CmdPipelineBarrier(cb, readers | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &waw, 0, nullptr, 0, nullptr);
        for (const DeviceData::StereoBlockWrite& w : writes) d->CmdUpdateBuffer(cb, d->stereoBuffer, w.offset, sizeof(w.v), w.v);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        r = d->EndCommandBuffer(cb);
    }
    if (r == VK_SUCCESS)
    {
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        const auto ql = FgQueueLock();
        r = d->QueueSubmit(queue, 1, &si, fence);
    }
    if (r != VK_SUCCESS)
    {
        // The fence was reset and never scheduled: an empty submit signals it, so the ring can wait on it again.
        const auto ql = FgQueueLock();
        d->QueueSubmit(queue, 0, nullptr, fence);
        static std::atomic<int> s_log{ 4 };
        if (s_log.fetch_sub(1, std::memory_order_relaxed) > 0) Log("[stereo] stereo buffer write failed (%d): the queue keeps the previous values\n", (int)r);
        previous();
        return false;
    }
    std::lock_guard<std::mutex> g(d->stereoValuesLock);
    d->stereoFlushed[queue] = gen;
    d->stereoBufferValues = values;
    if (written) *written = Drawn(d);
    return true;
}

void StereoParamsFlush(DeviceData* d, VkQueue queue, uint32_t cbCount, const VkCommandBuffer* cbs, StereoValues* written)
{
    if (!d->stereoBuffer || !d->stereoGpuWrites)
    {
        if (written)
        {
            std::lock_guard<std::mutex> g(d->stereoValuesLock);
            *written = Drawn(d);
        }
        return;
    }
    std::vector<DepthEvent> events;
    CmdStateDepthEvents(d, cbCount, cbs, events);
    bool hold = false, proven = false;
    int mode = 0;
    {
        std::lock_guard<std::mutex> g(d->frameStartLock);
        const FrameStarts::Decision dec = d->frameStarts.Begin(events, d->frames);
        proven = dec.proven;
        bool scene = false;
        for (const DepthEvent& e : events)
            if (e.clear)
                for (VkImage s : d->sceneDepths) scene |= s && (uint64_t)s == e.image;
        if (scene) d->frameStartAt = d->frames;
        const bool sceneSeen = d->frameStartAt != UINT32_MAX && d->frames - d->frameStartAt <= kFrameStartHold;
        FrameStarts::Rule rule = FrameStarts::RuleNone;
        hold = !d->frameStarts.MayChange(dec, d->frames, scene, sceneSeen, &rule);
        mode = (int)rule;
        if (!events.empty() && !d->startTraceAt && !d->startTraceRuns) d->startTraceAt = d->frames + kTraceFirst;
        if (mode != d->frameStartMode)
        {
            d->frameStartMode = mode;
            static std::atomic<int> s_logged{ 0 };
            if (s_logged.fetch_add(1, std::memory_order_relaxed) < (gInfo.CollectDebugInformation ? kRuleLogsDebug : kRuleLogs))
            {
                if (mode == 2) Log("[stereo] frame starts proven (a submit clears a depth buffer and nothing after it tests against depth drawn before): a change of the stereo values waits for the next one\n");
                else if (mode == 3) Log("[stereo] no frame start proven now: the stereo values keep still until one is\n");
                else if (mode == 1) Log("[stereo] frame starts seen (a submit clears the scene depth), none proven: a change of the stereo values waits for the next one\n");
                else Log("[stereo] no frame start for %u presents: a change of the stereo values goes ahead of a queue's first submit after the present\n",
                         kFrameStartHold);
            }
        }
    }
    const bool wrote = WriteStereoBuffer(d, queue, hold, written);
    std::lock_guard<std::mutex> g(d->frameStartLock);
    const bool split = d->frameStarts.End(events, wrote);
    if (wrote) ++d->startWrites[mode];
    const bool debug = gInfo.CollectDebugInformation != 0;
    if (!d->startTraceLeft && !(debug && (wrote || split))) return;
    std::string line;
    for (size_t i = 0; i < events.size() && i < 32; ++i)
    {
        const DepthEvent& e = events[i];
        char b[32];
        if (e.clear) line += i ? ", clear " : "clear ";
        else { snprintf(b, sizeof(b), "%s%u on ", i ? ", " : "", e.draws); line += b; }
        AppendDepthName(line, e.image, e.w, e.h);
    }
    if (events.size() > 32) line += ", ...";
    if (events.empty()) line = "no depth events";
    // With CollectDebugInformation: a change that split a depth buffer of its own frame (what shows as a flash), with
    // the submit it went ahead of and the one that drew on the older content.
    if (debug && wrote) { d->startWriteLine = line; d->startWriteFrame = d->frames; d->startWriteRule = mode; }
    if (debug && split)
    {
        // Mostly single draws that refill a small depth target the game never clears, which split nothing: few lines.
        static std::atomic<int> s_log{ 16 };
        if (s_log.fetch_sub(1, std::memory_order_relaxed) > 0)
        {
            const FrameStarts::Stats& st = d->frameStarts.PeekStats();
            std::string name;
            AppendDepthName(name, st.splitImage, st.splitW, st.splitH);
            Log("[stereo split %u] %u draws on %s tested against depth drawn before the change at present %u (rule %d), which went ahead of the submit: %s | drawn in the submit: %s\n",
                d->frames, st.splitDraws, name.c_str(), d->startWriteFrame, d->startWriteRule, d->startWriteLine.c_str(), line.c_str());
        }
    }
    if (!d->startTraceLeft) return;
    Log("[stereo trace %u] submit (thread %lu, %u buffers) %s%s: %s\n", d->frames, (unsigned long)GetCurrentThreadId(), cbCount,
        wrote ? "values change" : hold ? "no start" : "a start, nothing to change", proven ? " (proven start)" : "", line.c_str());
}

}} // namespace wiz3d::vk

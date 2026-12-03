/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// KytyPS5 (Demon's Souls): tile lists a compute chain builds from the G-buffer through device addresses in a
// per-dispatch block (<VKKyty><TileChain>); the chain runs for the right eye too, on a copy naming the right's lists.

#include "Layer.h"
#include "FamilyVK.h"
#include "../S3DAPI/GlobalData.h"
#include <smmintrin.h>
#include <stdio.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <string.h>
#include <unordered_map>
#include <vector>

namespace wiz3d { namespace vk {

namespace {

const VkDeviceSize kTwinBytes = 32ull << 20;     // the lists are ~1.5 MB at 4K
const VkDeviceSize kRingBytes = 8ull << 20;      // ~50 blocks a frame: many frames in flight's worth
const size_t       kBlockBytes = 4096;           // the largest block of 266 dumped shaders is 2.2 KB
const unsigned     kStaleFrames = 8;             // a chain that stopped running: its addresses may have moved on

struct TileRange { VkDeviceAddress left; VkDeviceSize size, twinOff; unsigned frame; };

// A chain shader and the block offsets of the lists it fills, read from its SPIR-V (the CRC pins the offsets): the
// profile's <VKKyty><TileChain ComputeShader= Lists="a b"/> children (TilesLoadProfile).
struct ChainShader { uint32_t crc; uint32_t lists[2]; };
std::vector<ChainShader> s_chain;
std::vector<uint32_t> s_writers;   // <ChainWriter>: compute shaders filling descriptor-bound lists, args and GDS counters

const VkDeviceSize kChainBytes = 128ull << 20;   // the right eye's copies, and the left's saved bytes
const VkDeviceSize kChainRange = 48ull << 20;    // a larger written range (a whole-memory table) is not copied

const ChainShader* ChainFor(uint32_t crc)
{
    for (const ChainShader& c : s_chain) if (c.crc == crc) return &c;
    return nullptr;
}

} // namespace

void TilesLoadProfile()
{
    s_chain.clear();
    for (const ProfileEntry* e : ChildEntries("VKKyty"))
    {
        ChainShader c = {};
        if (EntryValue(*e, "@") != "TileChain" || sscanf_s(EntryValue(*e, "ComputeShader").c_str(), "0x%x", &c.crc) != 1) continue;
        sscanf_s(EntryValue(*e, "Lists").c_str(), "%u %u", &c.lists[0], &c.lists[1]);
        for (uint32_t& k : c.lists)
            if (k >= kBlockBytes)
            {
                Log("[tile] profile: chain %08X list offset %u is past the %zu-byte block: dropped\n", c.crc, k, kBlockBytes);
                k = 0;
            }
        s_chain.push_back(c);
    }
    s_writers = ChildShaders("VKKyty", "ChainWriter");
    Log("[tile] profile: %zu chain shader(s), %zu chain writer(s)\n", s_chain.size(), s_writers.size());
}

struct TileState
{
    std::mutex lock;
    std::map<VkDeviceAddress, VkBuffer> bda;         // every device-address buffer, by its address
    std::unordered_map<VkBuffer, VkDeviceAddress> addrOf;
    VkBuffer twin = VK_NULL_HANDLE, ring = VK_NULL_HANDLE;
    VkDeviceMemory twinMem = VK_NULL_HANDLE, ringMem = VK_NULL_HANDLE;
    VkDeviceAddress twinAddr = 0, ringAddr = 0;
    uint8_t* ringMap = nullptr;
    VkDeviceSize twinHead = 0, ringHead = 0;
    bool failed = false;
    std::vector<TileRange> ranges;
    std::unordered_map<VkPipeline, bool> noLists;    // a block's layout is the shader's: its first scan decides
    uint64_t objGen = 0;
    unsigned chainRuns = 0, repoints = 0, logged = 0;
    // <ChainWriter>: each written range's right-eye copy at copyOff in `copy`; `save` holds the left's bytes meanwhile.
    struct Range { VkBuffer buffer; VkDeviceSize off, size, copyOff; unsigned seeded, used; };
    std::vector<Range> ranges2;
    VkBuffer copy = VK_NULL_HANDLE, save = VK_NULL_HANDLE;
    VkDeviceMemory copyMem = VK_NULL_HANDLE, saveMem = VK_NULL_HANDLE;
    VkDeviceSize copyHead = 0;
    bool chainFailed = false;
    unsigned writerRuns = 0, swaps = 0, chainLogged = 0;
    // bufferTrips: the right eye's copies of ranges holding a doubled image's bytes (buffer null: free), by last write.
    struct Trip { VkBuffer buffer; VkDeviceSize off, size, room; VkBuffer twin; VkDeviceMemory mem; unsigned frame; uint64_t order; };
    std::vector<Trip> trips;
    std::atomic<bool> tripsOn{ false };
    uint64_t tripOrder = 0;
    unsigned tripLogged = 0;
};

void TilesInit(DeviceData* d)
{
    if (Traits().tileLists) d->tiles = new TileState;
}

void TilesDestroy(DeviceData* d)
{
    TileState* t = d->tiles;
    if (!t) return;
    if (t->twin) d->DestroyBuffer(d->device, t->twin, nullptr);
    if (t->twinMem) d->FreeMemory(d->device, t->twinMem, nullptr);
    if (t->ring) d->DestroyBuffer(d->device, t->ring, nullptr);
    if (t->ringMem) d->FreeMemory(d->device, t->ringMem, nullptr);
    if (t->copy) d->DestroyBuffer(d->device, t->copy, nullptr);
    if (t->copyMem) d->FreeMemory(d->device, t->copyMem, nullptr);
    if (t->save) d->DestroyBuffer(d->device, t->save, nullptr);
    if (t->saveMem) d->FreeMemory(d->device, t->saveMem, nullptr);
    for (const TileState::Trip& r : t->trips) { d->DestroyBuffer(d->device, r.twin, nullptr); d->FreeMemory(d->device, r.mem, nullptr); }
    delete t;
    d->tiles = nullptr;
}

void TileNoteBuffer(DeviceData* d, VkBuffer buffer)
{
    TileState* t = d->tiles;
    if (!t || !d->GetBufferDeviceAddress) return;
    VkBufferUsageFlags usage = 0;
    {
        std::shared_lock<std::shared_mutex> g(d->lock);
        auto it = d->buffers.find(buffer);
        if (it != d->buffers.end()) usage = it->second.usage;
    }
    if (!(usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) return;
    VkBufferDeviceAddressInfo info = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    info.buffer = buffer;
    const VkDeviceAddress a = d->GetBufferDeviceAddress(d->device, &info);
    std::lock_guard<std::mutex> g(t->lock);
    t->bda[a] = buffer;
    t->addrOf[buffer] = a;
}

// The game's buffers move (its compaction, a level load): a list's address then belongs to something else.
void TileForgetBuffer(DeviceData* d, VkBuffer buffer, VkDeviceSize size)
{
    TileState* t = d->tiles;
    if (!t) return;
    TripForget(d, buffer, 0, size);
    std::lock_guard<std::mutex> g(t->lock);
    auto it = t->addrOf.find(buffer);
    if (it == t->addrOf.end()) return;
    const VkDeviceAddress a = it->second;
    t->addrOf.erase(it);
    auto bit = t->bda.find(a);
    if (bit != t->bda.end() && bit->second == buffer) t->bda.erase(bit);
    t->ranges.erase(std::remove_if(t->ranges.begin(), t->ranges.end(), [&](const TileRange& r) { return r.left >= a && r.left < a + size; }), t->ranges.end());
}

static VkBuffer AddressBuffer(DeviceData* d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, VkDeviceMemory* mem, VkDeviceAddress* addr)
{
    VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer b = VK_NULL_HANDLE;
    if (d->CreateBuffer(d->device, &ci, nullptr, &b) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->device, b, &req);
    VkMemoryAllocateFlagsInfo flags = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags };
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, want, UINT32_MAX);
    if (mai.memoryTypeIndex == UINT32_MAX || d->AllocateMemory(d->device, &mai, nullptr, mem) != VK_SUCCESS || d->BindBufferMemory(d->device, b, *mem, 0) != VK_SUCCESS)
    {
        if (*mem) d->FreeMemory(d->device, *mem, nullptr);
        *mem = VK_NULL_HANDLE;
        d->DestroyBuffer(d->device, b, nullptr);
        return VK_NULL_HANDLE;
    }
    VkBufferDeviceAddressInfo info = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    info.buffer = b;
    *addr = d->GetBufferDeviceAddress(d->device, &info);
    return b;
}

static bool EnsureBuffers(DeviceData* d, TileState* t)
{
    if (t->twin && t->ring) return true;
    if (t->failed || !d->GetBufferDeviceAddress) return false;
    t->twin = AddressBuffer(d, kTwinBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t->twinMem, &t->twinAddr);
    t->ring = AddressBuffer(d, kRingBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &t->ringMem, &t->ringAddr);
    void* map = nullptr;
    if (!t->twin || !t->ring || d->MapMemory(d->device, t->ringMem, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS)
    {
        t->failed = true;
        Log("[tile] no right-eye lists: buffers failed (twin %p ring %p)\n", (void*)t->twin, (void*)t->ring);
        return false;
    }
    t->ringMap = (uint8_t*)map;
    Log("[tile] right-eye lists at %016llX, blocks at %016llX\n", (unsigned long long)t->twinAddr, (unsigned long long)t->ringAddr);
    return true;
}

// The mapped bytes at a device address, or null: the game's device-local buffers have none, its upload ring does.
static const uint8_t* HostAt(DeviceData* d, TileState* t, VkDeviceAddress a, VkDeviceSize* avail)
{
    auto it = t->bda.upper_bound(a);
    if (it == t->bda.begin()) return nullptr;
    --it;
    std::shared_lock<std::shared_mutex> g(d->lock);
    auto bit = d->buffers.find(it->second);
    if (bit == d->buffers.end() || bit->second.size < (1ull << 20)) return nullptr;
    const VkDeviceSize into = a - it->first;
    if (into >= bit->second.size) return nullptr;
    auto mit = d->memory.find(bit->second.memory);
    if (mit == d->memory.end() || !mit->second.mapped) return nullptr;
    const VkDeviceSize memOff = bit->second.offset + into;
    if (memOff < mit->second.mapOff || memOff >= mit->second.mapOff + mit->second.mapSize) return nullptr;
    *avail = (std::min)(bit->second.size - into, mit->second.mapOff + mit->second.mapSize - memOff);
    return (const uint8_t*)mit->second.mapped + (memOff - mit->second.mapOff);
}

// The ring is write-combined: ordinary reads crawl there (ReBAR), streaming loads do not.
static void ReadBlock(uint8_t* dst, const uint8_t* src, size_t n)
{
    if ((uintptr_t)src & 15) { memcpy(dst, src, n); return; }
    _mm_mfence();
    for (size_t i = 0; i < n; i += 16)
        _mm_storeu_si128((__m128i*)(dst + i), _mm_stream_load_si128((__m128i*)(src + i)));
}

static void RegisterList(DeviceData* d, TileState* t, const uint8_t* block, uint32_t k, size_t n)
{
    if (k + 12 > n) return;
    uint64_t a = 0;
    uint32_t dwords = 0;
    memcpy(&a, block + k, 8);
    memcpy(&dwords, block + k + 8, 4);
    const VkDeviceSize size = (VkDeviceSize)dwords * 4;
    if (!a || !size || size > kTwinBytes / 2) return;
    for (TileRange& r : t->ranges)
        if (a >= r.left && a + size <= r.left + r.size) { r.frame = d->frames; return; }
    if (!EnsureBuffers(d, t)) return;
    t->ranges.erase(std::remove_if(t->ranges.begin(), t->ranges.end(), [&](const TileRange& r) { return r.left >= a && r.left < a + size; }), t->ranges.end());
    VkDeviceSize off = (t->twinHead + 255) & ~(VkDeviceSize)255;
    if (off + size > kTwinBytes) { t->ranges.clear(); off = 0; }
    t->ranges.push_back({ a, size, off, d->frames });
    t->twinHead = off + size;
    t->noLists.clear();
    Log("[tile] list %016llX, %llu KB, right copy at +%llX\n", (unsigned long long)a, (unsigned long long)(size >> 10), (unsigned long long)off);
}

bool TileChainShader(DeviceData* d, uint32_t crc)
{
    return d->tiles && ChainFor(crc);
}

bool TileRightBlock(DeviceData* d, VkPipeline pipeline, uint32_t crc, uint32_t* pc, uint32_t dwords)
{
    TileState* t = d->tiles;
    if (!t) return false;
    std::lock_guard<std::mutex> g(t->lock);
    const ChainShader* chain = ChainFor(crc);
    if (!chain)
    {
        if (t->ranges.empty()) return false;
        const uint64_t gen = d->objGen.load(std::memory_order_acquire);
        if (t->objGen != gen) { t->noLists.clear(); t->objGen = gen; }
        if (t->noLists.count(pipeline)) return false;
    }
    // The block's address sits among the push data (dwords 2-3, or 8-9 in some shaders): the pair landing in a mapped
    // buffer.
    const uint8_t* host = nullptr;
    VkDeviceSize avail = 0;
    uint32_t at = 0;
    for (; at + 1 < dwords; ++at)
    {
        const uint64_t a = (uint64_t)pc[at] | ((uint64_t)pc[at + 1] << 32);
        if (a && !(a & 15) && (host = HostAt(d, t, a, &avail)) != nullptr) break;
    }
    if (!host) return false;
    alignas(16) uint8_t block[kBlockBytes];
    const size_t n = (size_t)(std::min)((VkDeviceSize)kBlockBytes, avail & ~(VkDeviceSize)15);
    if (n < 16) return false;
    ReadBlock(block, host, n);
    if (chain)
    {
        for (uint32_t k : chain->lists) if (k) RegisterList(d, t, block, k, n);
        ++t->chainRuns;
    }
    bool hit = false;
    for (size_t off = 0; off + 12 <= n; off += 4)
    {
        uint64_t v;
        memcpy(&v, block + off, 8);
        if (!v) continue;
        for (const TileRange& r : t->ranges)
        {
            if (v < r.left || v >= r.left + r.size || d->frames - r.frame > kStaleFrames) continue;
            uint32_t len;
            memcpy(&len, block + off + 8, 4);
            if (v + (uint64_t)len * 4 > r.left + r.size) break;
            v += t->twinAddr + r.twinOff - r.left;
            memcpy(block + off, &v, 8);
            hit = true;
            break;
        }
    }
    if (!hit)
    {
        if (!chain) t->noLists[pipeline] = true;
        return false;
    }
    VkDeviceSize head = (t->ringHead + 15) & ~(VkDeviceSize)15;
    if (head + n > kRingBytes) head = 0;
    memcpy(t->ringMap + head, block, n);
    t->ringHead = head + n;
    const uint64_t right = t->ringAddr + head;
    pc[at] = (uint32_t)right;
    pc[at + 1] = (uint32_t)(right >> 32);
    ++t->repoints;
    if (gInfo.CollectDebugInformation && d->frames - t->logged >= 600)
    {
        t->logged = d->frames;
        Log("[tile %u] lists=%zu chain runs=%u right blocks=%u (since the last row)\n", d->frames, t->ranges.size(), t->chainRuns, t->repoints);
        t->chainRuns = t->repoints = 0;
    }
    return true;
}

bool TileRightArgs(DeviceData* d, VkBuffer buf, VkDeviceSize off, VkBuffer* out, VkDeviceSize* outOff)
{
    TileState* t = d->tiles;
    if (!t) return false;
    std::lock_guard<std::mutex> g(t->lock);
    auto it = t->addrOf.find(buf);
    if (it == t->addrOf.end()) return false;
    const VkDeviceAddress a = it->second + off;
    for (const TileRange& r : t->ranges)
    {
        if (a < r.left || a + 12 > r.left + r.size || d->frames - r.frame > kStaleFrames) continue;
        *out = t->twin;
        *outOff = r.twinOff + (a - r.left);
        return true;
    }
    return false;
}

// <ChainWriter>: classifiers and arg writers that fill lists, indirect args and GDS counters through bound ranges run per
// eye too. Their right runs, and right runs reading those ranges, swap the right's copies in and the left's bytes back.
bool ChainOn(DeviceData* d) { return d->tiles && !s_writers.empty(); }

bool ChainWriter(DeviceData* d, uint32_t crc)
{
    return d->tiles && !s_writers.empty() && std::find(s_writers.begin(), s_writers.end(), crc) != s_writers.end();
}

static void Bar(DeviceData* d, VkCommandBuffer cb, VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds, VkAccessFlags da)
{
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da };
    d->CmdPipelineBarrier(cb, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
const VkPipelineStageFlags kAll = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kXfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
const VkAccessFlags kXferRW = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
const VkAccessFlags kAnyRW = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;

// Lock held.
static TileState::Range* ChainRange(DeviceData* d, TileState* t, VkBuffer b, VkDeviceSize off, VkDeviceSize size)
{
    for (TileState::Range& r : t->ranges2) if (r.buffer == b && r.off == off && r.size == size) return &r;
    if (!size || size > kChainRange || t->chainFailed || !d->GetBufferDeviceAddress) return nullptr;
    if (!t->copy)
    {
        VkDeviceAddress a = 0;
        const VkBufferUsageFlags u = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        t->copy = AddressBuffer(d, kChainBytes, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t->copyMem, &a);
        t->save = AddressBuffer(d, kChainBytes, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t->saveMem, &a);
        if (!t->copy || !t->save) { t->chainFailed = true; Log("[chain] no right-eye copies: buffers failed\n"); return nullptr; }
    }
    // Ranges no writer filled lately (per-frame blocks of the upload ring) leave the table; their room comes back at the wrap.
    if (t->ranges2.size() > 256)
        t->ranges2.erase(std::remove_if(t->ranges2.begin(), t->ranges2.end(), [&](const TileState::Range& r) { return d->frames - r.used > 8; }), t->ranges2.end());
    VkDeviceSize at = (t->copyHead + 255) & ~(VkDeviceSize)255;
    if (at + size > kChainBytes) { t->ranges2.clear(); at = 0; }
    t->ranges2.push_back({ b, off, size, at, ~0u, d->frames });
    t->copyHead = at + size;
    if (t->chainLogged < 64) { ++t->chainLogged; Log("[chain] range %p+%llX/%llX, right copy at +%llX\n", (void*)b, (unsigned long long)off, (unsigned long long)size, (unsigned long long)at); }
    return &t->ranges2.back();
}

// A writer, before its left run: a range's first write this frame takes the game's bytes (GDS counters as reset).
void ChainSeed(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainBind>& binds)
{
    TileState* t = d->tiles;
    if (!t) return;
    std::vector<std::pair<VkBuffer, VkBufferCopy>> todo;
    {
        std::lock_guard<std::mutex> g(t->lock);
        for (const ChainBind& b : binds)
        {
            TileState::Range* r = b.written ? ChainRange(d, t, b.buffer, b.offset, b.size) : nullptr;
            if (!r || r->seeded == d->frames) continue;
            r->seeded = r->used = d->frames;
            todo.push_back({ b.buffer, { b.offset, r->copyOff, b.size } });
        }
        ++t->writerRuns;
    }
    if (todo.empty()) return;
    Bar(d, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kXfer, kXferRW);
    for (const auto& c : todo) d->CmdCopyBuffer(cb, c.first, t->copy, 1, &c.second);
    Bar(d, cb, kXfer, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, kAnyRW);
}

// Before a right run: the right's copies of the tracked ranges it binds into the game's ranges, the left's bytes into
// `save`. A reader swaps only for a list or args range, not for a whole buffer alone (GDS, bound by every Kyty dispatch).
bool ChainSwapIn(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainBind>& binds, VkBuffer args, VkDeviceSize argsOff, bool writer,
                 std::vector<ChainSwap>& swapped)
{
    TileState* t = d->tiles;
    swapped.clear();
    if (!t) return false;
    {
        std::lock_guard<std::mutex> g(t->lock);
        if (!t->copy || t->ranges2.empty()) return false;
        bool reason = writer;
        auto mark = [&](VkBuffer b, VkDeviceSize off, VkDeviceSize size, bool whole)
        {
            for (TileState::Range& r : t->ranges2)
            {
                if (r.buffer != b || off >= r.off + r.size || r.off >= off + size || r.seeded == ~0u || d->frames - r.seeded > 2) continue;
                if (!whole) reason = true;
                bool have = false;
                for (const ChainSwap& s : swapped) have = have || (s.off == r.off && s.size == r.size && s.buffer == r.buffer);
                if (have) continue;
                r.used = d->frames;
                swapped.push_back({ r.buffer, r.off, r.size, r.copyOff });
            }
        };
        for (const ChainBind& b : binds) mark(b.buffer, b.offset, b.size, b.whole);
        if (args) mark(args, argsOff, 12, false);
        if (!reason) { swapped.clear(); return false; }
        if (!swapped.empty()) ++t->swaps;
        if (gInfo.CollectDebugInformation && d->frames - t->logged >= 600)
        {
            t->logged = d->frames;
            Log("[chain %u] ranges=%zu writer runs=%u right swaps=%u (since the last row)\n", d->frames, t->ranges2.size(), t->writerRuns, t->swaps);
            t->writerRuns = t->swaps = 0;
        }
    }
    if (swapped.empty()) return false;
    Bar(d, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kXfer, kXferRW);
    for (const ChainSwap& s : swapped) { const VkBufferCopy c = { s.off, s.copyOff, s.size }; d->CmdCopyBuffer(cb, s.buffer, t->save, 1, &c); }
    Bar(d, cb, kXfer, VK_ACCESS_TRANSFER_WRITE_BIT, kXfer, kXferRW);
    for (const ChainSwap& s : swapped) { const VkBufferCopy c = { s.copyOff, s.off, s.size }; d->CmdCopyBuffer(cb, t->copy, s.buffer, 1, &c); }
    Bar(d, cb, kXfer, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, kAnyRW);
    return true;
}

// After the right run: a writer's results into the right's copies, then the left's bytes back.
void ChainSwapOut(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainSwap>& swapped, bool writer)
{
    TileState* t = d->tiles;
    if (!t || swapped.empty()) return;
    Bar(d, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kXfer, kXferRW);
    if (writer)
    {
        for (const ChainSwap& s : swapped) { const VkBufferCopy c = { s.off, s.copyOff, s.size }; d->CmdCopyBuffer(cb, s.buffer, t->copy, 1, &c); }
        Bar(d, cb, kXfer, VK_ACCESS_TRANSFER_WRITE_BIT, kXfer, kXferRW);
    }
    for (const ChainSwap& s : swapped) { const VkBufferCopy c = { s.copyOff, s.off, s.size }; d->CmdCopyBuffer(cb, t->save, s.buffer, 1, &c); }
    Bar(d, cb, kXfer, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, kAnyRW);
}

// The game's fills and updates of a tracked range (GDS counter resets) reach the right's copy too.
void ChainMirror(DeviceData* d, VkCommandBuffer cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize size, const void* data, uint32_t fill)
{
    TileState* t = d->tiles;
    if (!t || s_writers.empty()) return;
    struct M { VkDeviceSize to, n, from; };
    std::vector<M> ms;
    {
        std::lock_guard<std::mutex> g(t->lock);
        if (!t->copy) return;
        const VkDeviceSize end = size == VK_WHOLE_SIZE ? ~(VkDeviceSize)0 : off + size;
        for (const TileState::Range& r : t->ranges2)
        {
            if (r.buffer != dst || off >= r.off + r.size || r.off >= end) continue;
            const VkDeviceSize lo = (std::max)(off, r.off), hi = (std::min)(end, r.off + r.size);
            ms.push_back({ r.copyOff + (lo - r.off), hi - lo, lo - off });
        }
    }
    for (const M& m : ms)
        if (data) d->CmdUpdateBuffer(cb, t->copy, m.to, m.n, (const uint8_t*)data + m.from);
        else d->CmdFillBuffer(cb, t->copy, m.to, m.n, fill);
}

// bufferTrips through compute (TripStep): the game's range keeps the left eye's bytes, the right's are in a copy of it,
// until something else is written there. Kept per device: the write and the read may be in two command buffers.
const VkDeviceSize kTripBytes = 512ull << 20;

// A texel's bytes in the formats such an image has, 0 for others.
uint32_t TripTexelBytes(VkFormat f)
{
    switch (f)
    {
    case VK_FORMAT_R8_UNORM: return 1;
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R16_UNORM: return 2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SRGB_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R16G16_SFLOAT: return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R32G32_SFLOAT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    default: return 0;
    }
}

static bool TripLive(DeviceData* d, const TileState::Trip& r) { return r.buffer && d->frames - r.frame <= 2; }

// Points a right run's range at its copy; the order of the copy's last write, 0 when the range has none.
uint64_t TripTwin(DeviceData* d, VkDescriptorBufferInfo& b)
{
    TileState* t = d->tiles;
    if (!t || !t->tripsOn) return 0;
    std::lock_guard<std::mutex> g(t->lock);
    for (const TileState::Trip& r : t->trips)
        if (r.buffer == b.buffer && b.offset >= r.off && b.range <= r.size && b.offset - r.off <= r.size - b.range && TripLive(d, r))
        {
            b.buffer = r.twin; b.offset -= r.off;
            return r.order;
        }
    return 0;
}

void TripForget(DeviceData* d, VkBuffer buffer, VkDeviceSize off, VkDeviceSize size)
{
    TileState* t = d->tiles;
    if (!t || !t->tripsOn) return;
    std::lock_guard<std::mutex> g(t->lock);
    for (TileState::Trip& r : t->trips)
        if (r.buffer == buffer && off < r.off + r.size && (size == VK_WHOLE_SIZE || r.off < off + size)) r.buffer = VK_NULL_HANDLE;
}

// This range now holds a doubled image's bytes: gives it a right copy, a free one of a fitting size first.
bool TripKeep(DeviceData* d, VkBuffer buffer, VkDeviceSize off, VkDeviceSize size)
{
    TileState* t = d->tiles;
    if (!t || !d->GetBufferDeviceAddress) return false;
    std::lock_guard<std::mutex> g(t->lock);
    TileState::Trip* slot = nullptr;
    for (TileState::Trip& r : t->trips) if (r.buffer == buffer && r.off == off && r.size == size) slot = &r;
    for (TileState::Trip& r : t->trips)
        if (&r != slot && r.buffer == buffer && off < r.off + r.size && r.off < off + size) r.buffer = VK_NULL_HANDLE;
    for (TileState::Trip& r : t->trips) if (!slot && !TripLive(d, r) && r.room >= size && r.room / 4 <= size) slot = &r;
    if (!slot)
    {
        VkDeviceSize held = size;
        for (size_t i = 0; i < t->trips.size();)
        {
            TileState::Trip& r = t->trips[i];
            if (d->frames - r.frame <= 64) { held += r.room; ++i; continue; }   // a size the game left long ago: no frame in flight reads it
            d->DestroyBuffer(d->device, r.twin, nullptr);
            d->FreeMemory(d->device, r.mem, nullptr);
            t->trips.erase(t->trips.begin() + i);
        }
        TileState::Trip n = {};
        VkDeviceAddress a = 0;
        if (held <= kTripBytes) n.twin = AddressBuffer(d, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &n.mem, &a);
        if (t->tripLogged < 32) { ++t->tripLogged; Log("[trip] %p+%llX/%llX: %s, %llu MB held\n", (void*)buffer, (unsigned long long)off, (unsigned long long)size, n.twin ? "the right eye has its own copy" : "NO room for a right copy", (unsigned long long)(held >> 20)); }
        if (!n.twin) return false;
        n.room = size;
        t->trips.push_back(n);
        slot = &t->trips.back();
    }
    slot->buffer = buffer; slot->off = off; slot->size = size; slot->frame = d->frames; slot->order = ++t->tripOrder;
    t->tripsOn = true;
    return true;
}

}} // namespace wiz3d::vk

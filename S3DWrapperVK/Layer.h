/*
* Project : wiz3D
* Copyright (C) Akshay Hegde 2026
*/

// Layer core: x += sep * (w - conv) in every vertex stage from our block at kStereoSet, right-eye siblings for
// scene targets, each pass into them replayed with right-eye bindings, and the eyes composited at present.

#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <string>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <shared_mutex>
#include <atomic>
#include <spirv/unified1/spirv.hpp11>
#include "FsPatch.h"
#include "ProfileVK.h"
#include "FrameStarts.h"

namespace wiz3d { namespace vk {

// Every instance and physical-device function the layer calls, resolved through the next layer's
// vkGetInstanceProcAddr.
#define WIZ3D_VK_INSTANCE_FUNCS(X)               \
    X(DestroyInstance)                           \
    X(EnumeratePhysicalDevices)                  \
    X(GetPhysicalDeviceProperties)               \
    X(GetPhysicalDeviceMemoryProperties)         \
    X(GetPhysicalDeviceFeatures)                 \
    X(GetPhysicalDeviceFormatProperties)         \
    X(GetPhysicalDeviceQueueFamilyProperties)    \
    X(EnumerateDeviceExtensionProperties)        \
    X(GetPhysicalDeviceProperties2)              \
    X(GetPhysicalDeviceMemoryProperties2)        \
    X(GetPhysicalDeviceFeatures2)                \
    X(CreateWin32SurfaceKHR)                     \
    X(CreateDevice)

// Resolved through the next layer's vkGetDeviceProcAddr. Every device-level
// function the layer forwards or issues itself.
#define WIZ3D_VK_DEVICE_FUNCS(X)                 \
    X(DestroyDevice)                             \
    X(GetDeviceQueue)                            \
    X(GetDeviceQueue2)                           \
    X(QueueSubmit)                               \
    X(QueueBindSparse)                           \
    X(QueueWaitIdle)                             \
    X(DeviceWaitIdle)                            \
    X(CreateSwapchainKHR)                        \
    X(DestroySwapchainKHR)                       \
    X(GetSwapchainImagesKHR)                     \
    X(AcquireNextImageKHR)                       \
    X(QueuePresentKHR)                           \
    X(AllocateMemory)                            \
    X(FreeMemory)                                \
    X(MapMemory)                                 \
    X(UnmapMemory)                               \
    X(CreateBuffer)                              \
    X(DestroyBuffer)                             \
    X(GetBufferMemoryRequirements)               \
    X(BindBufferMemory)                          \
    X(BindBufferMemory2)                         \
    X(QueueSubmit2)                              \
    X(CreateImage)                               \
    X(DestroyImage)                              \
    X(GetImageMemoryRequirements)                \
    X(GetImageMemoryRequirements2)               \
    X(BindImageMemory)                           \
    X(BindImageMemory2)                          \
    X(CreateImageView)                           \
    X(DestroyImageView)                          \
    X(CreateSampler)                             \
    X(DestroySampler)                            \
    X(CreateFramebuffer)                         \
    X(DestroyFramebuffer)                        \
    X(CreateRenderPass)                          \
    X(CreateRenderPass2)                         \
    X(DestroyRenderPass)                         \
    X(CreateShaderModule)                        \
    X(DestroyShaderModule)                       \
    X(CreateDescriptorSetLayout)                 \
    X(DestroyDescriptorSetLayout)                \
    X(CreatePipelineLayout)                      \
    X(DestroyPipelineLayout)                     \
    X(CreateGraphicsPipelines)                   \
    X(CreateComputePipelines)                    \
    X(DestroyPipeline)                           \
    X(CreateDescriptorPool)                      \
    X(DestroyDescriptorPool)                     \
    X(ResetDescriptorPool)                       \
    X(AllocateDescriptorSets)                    \
    X(FreeDescriptorSets)                        \
    X(UpdateDescriptorSets)                      \
    X(CreateDescriptorUpdateTemplate)            \
    X(DestroyDescriptorUpdateTemplate)           \
    X(UpdateDescriptorSetWithTemplate)           \
    X(CreateCommandPool)                         \
    X(DestroyCommandPool)                        \
    X(ResetCommandPool)                          \
    X(AllocateCommandBuffers)                    \
    X(FreeCommandBuffers)                        \
    X(BeginCommandBuffer)                        \
    X(EndCommandBuffer)                          \
    X(ResetCommandBuffer)                        \
    X(CreateFence)                               \
    X(DestroyFence)                              \
    X(WaitForFences)                             \
    X(ResetFences)                               \
    X(CreateSemaphore)                           \
    X(DestroySemaphore)                          \
    X(CmdBindPipeline)                           \
    X(CmdSetViewport)                            \
    X(CmdSetScissor)                             \
    X(CmdSetLineWidth)                           \
    X(CmdSetDepthBias)                           \
    X(CmdSetBlendConstants)                      \
    X(CmdSetDepthBounds)                         \
    X(CmdSetStencilCompareMask)                  \
    X(CmdSetStencilWriteMask)                    \
    X(CmdSetStencilReference)                    \
    X(CmdBindDescriptorSets)                     \
    X(CmdBindIndexBuffer)                        \
    X(CmdBindVertexBuffers)                      \
    X(CmdBindVertexBuffers2)                     \
    X(CmdDraw)                                   \
    X(CmdDrawIndexed)                            \
    X(CmdDrawIndirect)                           \
    X(CmdDrawIndexedIndirect)                    \
    X(CmdDrawIndirectCount)                      \
    X(CmdDrawIndexedIndirectCount)               \
    X(CmdDispatch)                               \
    X(CmdDispatchIndirect)                       \
    X(CmdCopyBuffer)                             \
    X(CmdCopyImage)                              \
    X(CmdBlitImage)                              \
    X(CmdCopyBufferToImage)                      \
    X(CmdCopyImageToBuffer)                      \
    X(CmdUpdateBuffer)                           \
    X(CmdFillBuffer)                             \
    X(CmdClearColorImage)                        \
    X(CmdClearDepthStencilImage)                 \
    X(CmdClearAttachments)                       \
    X(CmdResolveImage)                           \
    X(CmdSetEvent)                               \
    X(CmdResetEvent)                             \
    X(CmdWaitEvents)                             \
    X(CmdPipelineBarrier)                        \
    X(CmdBeginQuery)                             \
    X(CmdEndQuery)                               \
    X(CmdResetQueryPool)                         \
    X(CmdWriteTimestamp)                         \
    X(CreateQueryPool)                           \
    X(DestroyQueryPool)                          \
    X(GetQueryPoolResults)                       \
    X(CmdCopyQueryPoolResults)                   \
    X(CmdPushConstants)                          \
    X(CmdBeginRenderPass)                        \
    X(CmdNextSubpass)                            \
    X(CmdEndRenderPass)                          \
    X(CmdBeginRenderPass2)                       \
    X(CmdNextSubpass2)                           \
    X(CmdEndRenderPass2)                         \
    X(CmdBeginRendering)                         \
    X(CmdEndRendering)                           \
    X(CmdExecuteCommands)                        \
    X(CmdPipelineBarrier2)                       \
    X(CmdPushDescriptorSetKHR)                   \
    X(CmdPushDescriptorSetWithTemplateKHR)       \
    X(GetMemoryWin32HandlePropertiesKHR)

// Resolved like the list above plus the EXT alias, and legitimately null when the game did not enable the
// extension: extended dynamic state 1-3, vertex input, feedback loop, maintenance5, copy commands 2, semaphore import,
// external-memory export (Katanga), maintenance6's binds and pushes, maintenance4's create-info memory query.
#define WIZ3D_VK_OPTIONAL_DEVICE_FUNCS(X)        \
    X(GetBufferDeviceAddress)                    \
    X(ResetQueryPool)                            \
    X(CmdSetCullMode)                            \
    X(CmdSetFrontFace)                           \
    X(CmdSetPrimitiveTopology)                   \
    X(CmdSetViewportWithCount)                   \
    X(CmdSetScissorWithCount)                    \
    X(CmdSetDepthTestEnable)                     \
    X(CmdSetDepthWriteEnable)                    \
    X(CmdSetDepthCompareOp)                      \
    X(CmdSetDepthBoundsTestEnable)               \
    X(CmdSetStencilTestEnable)                   \
    X(CmdSetStencilOp)                           \
    X(CmdSetRasterizerDiscardEnable)             \
    X(CmdSetDepthBiasEnable)                     \
    X(CmdSetPrimitiveRestartEnable)              \
    X(CmdSetPatchControlPointsEXT)               \
    X(CmdSetLogicOpEXT)                          \
    X(CmdSetTessellationDomainOriginEXT)         \
    X(CmdSetDepthClampEnableEXT)                 \
    X(CmdSetPolygonModeEXT)                      \
    X(CmdSetRasterizationSamplesEXT)             \
    X(CmdSetSampleMaskEXT)                       \
    X(CmdSetAlphaToCoverageEnableEXT)            \
    X(CmdSetAlphaToOneEnableEXT)                 \
    X(CmdSetLogicOpEnableEXT)                    \
    X(CmdSetColorBlendEnableEXT)                 \
    X(CmdSetColorBlendEquationEXT)               \
    X(CmdSetColorWriteMaskEXT)                   \
    X(CmdSetColorBlendAdvancedEXT)               \
    X(CmdSetRasterizationStreamEXT)              \
    X(CmdSetConservativeRasterizationModeEXT)    \
    X(CmdSetExtraPrimitiveOverestimationSizeEXT) \
    X(CmdSetDepthClipEnableEXT)                  \
    X(CmdSetSampleLocationsEnableEXT)            \
    X(CmdSetProvokingVertexModeEXT)              \
    X(CmdSetLineRasterizationModeEXT)            \
    X(CmdSetLineStippleEnableEXT)                \
    X(CmdSetDepthClipNegativeOneToOneEXT)        \
    X(CmdSetColorWriteEnableEXT)                 \
    X(CmdSetVertexInputEXT)                      \
    X(CmdSetAttachmentFeedbackLoopEnableEXT)     \
    X(CmdBindIndexBuffer2)                       \
    X(CmdCopyImage2)                             \
    X(CmdBlitImage2)                             \
    X(CmdResolveImage2)                          \
    X(CmdCopyBufferToImage2)                     \
    X(CmdCopyImageToBuffer2)                     \
    X(CmdCopyBuffer2)                            \
    X(CmdDrawMeshTasksEXT)                       \
    X(CmdDrawMeshTasksIndirectEXT)               \
    X(CmdDrawMeshTasksIndirectCountEXT)          \
    X(CreateShadersEXT)                          \
    X(DestroyShaderEXT)                          \
    X(CmdBindShadersEXT)                         \
    X(CreateRayTracingPipelinesKHR)              \
    X(CmdBeginConditionalRenderingEXT)           \
    X(CmdEndConditionalRenderingEXT)             \
    X(CreateBufferView)                          \
    X(DestroyBufferView)                         \
    X(ImportSemaphoreWin32HandleKHR)             \
    X(GetMemoryWin32HandleKHR)                   \
    X(CmdBindDescriptorSets2)                    \
    X(CmdPushConstants2)                         \
    X(CmdPushDescriptorSet2)                     \
    X(CmdPushDescriptorSetWithTemplate2)         \
    X(GetDeviceImageMemoryRequirements)

struct InstanceData
{
    VkInstance                 instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr  nextGIPA = nullptr;
    uint32_t                   apiVersion = 0;
    std::mutex                 lock;
    std::unordered_map<VkSurfaceKHR, HWND> surfaces;   // the weaver needs the window
#define X(name) PFN_vk##name name = nullptr;
    WIZ3D_VK_INSTANCE_FUNCS(X)
#undef X
};

// Our descriptor set index for the stereo uniform block; game layouts are
// padded with empty sets up to it. NVIDIA allows 32 bound sets.
static const uint32_t kStereoSet = 8;

struct ImageInfo
{
    VkImageCreateInfo ci = {};           // pNext dropped
    bool              nvDedicated = false;
    VkImage           sibling = VK_NULL_HANDLE;
    VkDeviceMemory    siblingMem = VK_NULL_HANDLE;   // owned only when not a mirror
    VkDeviceSize      siblingMemSize = 0;             // of the owned allocation
    bool              siblingInMirror = false;
    VkDeviceMemory    gameMem = VK_NULL_HANDLE;
    VkDeviceSize      gameOff = 0;
    bool              swapchain = false;
    // Whether anything has written the sibling: an unwritten one reads as cleared memory in the right eye.
    // Touched under the device shared_mutex. The hot Cmd{Copy,Blit,Resolve,Clear}Image paths now take only a
    // shared lock to flip it to true (concurrent flips from different threads are benign since they write the
    // same value), the periodic end-frame reader at Layer.cpp:146 takes the exclusive lock.
    bool              siblingWritten = false;
    // Whether the game wrote the image itself: only a written image with a blank sibling is a real gap.
    bool              everWritten = false;
    // readColorBuffers (KeepRightFrame): the frames this target was last drawn in both eyes and last read back;
    // cpuLoaded: a transfer helper holding bytes the CPU just wrote.
    unsigned          rightDrawnFrame = ~0u;
    unsigned          readBackFrame = ~0u;
    bool              cpuLoaded = false;
    // Reloaded and not drawn in a later frame: a read-back now is the finished picture, not the CPU's input.
    unsigned          reloadFrame = ~0u;
    bool              finished = false;
    const char*       monoWhy = "";                   // ShouldDoubleImage's reason when it stayed mono (a literal)
};

// Game allocations that stereo images bind into get a mirror of the same size and type; siblings bind into it at the
// same offsets, so transient allocators aliasing several images over one range work for the right eye too.
struct MemoryInfo
{
    VkDeviceSize   size = 0;
    uint32_t       typeIndex = 0;
    bool           dedicated = false;
    VkMemoryAllocateFlags allocFlags = 0;  // repeated on the mirror for buffer twins (device-address memory)
    VkDeviceMemory mirror = VK_NULL_HANDLE;
    struct Range { VkDeviceSize off, size; VkImage image; };
    std::vector<Range> stereoRanges;       // live sibling binds, for alias counting
    // Host mapping, so uniform ranges can be read at submit (Constants.cpp)
    void*          mapped = nullptr;
    VkDeviceSize   mapOff = 0, mapSize = 0;
    unsigned       imageBinds = 0;         // images the game bound into this allocation (>1 = aliasing)
    // Mapped by the layer because the game never did, so its uniform ranges can be read and copied too.
    bool           layerMapped = false;
};

// Game buffers, for the constants path: a buffer carrying a camera gets a host-visible sibling that the right eye's
// shadow sets reference; its used ranges are copied and patched at submit.
struct BufferInfo
{
    VkDeviceSize       size = 0;
    VkBufferUsageFlags usage = 0;
    VkDeviceMemory     memory = VK_NULL_HANDLE;
    VkDeviceSize       offset = 0;
    VkBuffer           sibling = VK_NULL_HANDLE;
    VkDeviceMemory     siblingMem = VK_NULL_HANDLE;
    void*              siblingMapped = nullptr;
    // claimMirror: a second sibling only claimed camera keys write and read, so no unpatched copy lands on it.
    VkBuffer           claimSibling = VK_NULL_HANDLE;
    VkDeviceMemory     claimSiblingMem = VK_NULL_HANDLE;
    void*              claimSiblingMapped = nullptr;
    // Right-eye twin (VKBufferTwins): sparse buffers get a sparse twin whose binds mirror the game's
    // into mirror memory; GPU-only buffers get one bound into the mirror of their memory at the same offset.
    VkBufferCreateFlags flags = 0;
    VkBuffer           twin = VK_NULL_HANDLE;
};

struct ImageViewInfo
{
    VkImage     image = VK_NULL_HANDLE;
    VkImageView sibling = VK_NULL_HANDLE;
    VkImageSubresourceRange range = {};   // counts resolved: what a mono pass wrote here, copied to the sibling
};

// A doubled attachment of a framebuffer that stays mono because another attachment was refused.
struct MixedAttachment
{
    uint32_t index;                    // in the render pass's attachments
    VkImage  image, sibling;
    VkImageSubresourceRange range;
    uint32_t w, h;
};

struct FramebufferInfo
{
    VkFramebuffer sibling = VK_NULL_HANDLE;
    VkRenderPass  renderPass = VK_NULL_HANDLE;
    std::vector<VkImage> doubled;      // game images behind the sibling attachments
    std::vector<MixedAttachment> mixed;
    uint32_t      width = 0, height = 0, attachments = 0;   // names the target a pipeline drew into
    std::vector<VkImageView> views;    // the game's attachments
};

// A sibling whose game image has been destroyed: the replay may still have work reading it in flight.
struct RetiredImage
{
    VkImage        image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    unsigned       frame = 0;
};

struct DescriptorSetLayoutInfo
{
    std::vector<VkDescriptorSetLayoutBinding> bindings;
};

// A matrix inside a block at its true byte offset and stride: scalar-layout blocks put matrices at strides the
// 16-byte register scan cannot see, so the constants path tests these directly.
struct BlockMatrix
{
    uint32_t set, binding;
    uint32_t offset;      // bytes from the start of the block
    uint32_t stride;      // bytes between columns, or rows when row-major
    uint8_t  rows, cols;
    bool     colMajor;
    bool     ssbo;        // storage buffer, not uniform: the constants path never reads these
};

struct PipelineLayoutInfo
{
    bool     patched = false;            // carries our set at kStereoSet
    uint32_t gameSetCount = 0;
    std::vector<uint32_t> dynCounts;     // dynamic offsets each game set consumes
};

struct ShaderModuleInfo
{
    spv::ExecutionModel model = spv::ExecutionModel::Max;
    VkShaderModule      original = VK_NULL_HANDLE;   // unpatched twin (vertex stages)
    // Whether gl_Position is built from a uniform matrix, and where: only then can patching the projection move it.
    bool                selfShifted = true;   // carries the SPIR-V shift; false when constants serve it instead
    bool                posUsesMatrix = false;
    uint32_t            posSet = 0, posBinding = 0, posOffset = 0;
    uint64_t            posMask = 0;      // bit per 16-byte register the position chain multiplies by
    std::vector<uint64_t> storageWrites;  // (set << 32 | binding) of writable storage buffers
    bool                countsOnly = false;   // atomics on buffers, no storage image (AnalyzeStorageWrites)
    uint32_t            crc = 0;          // names the vk_<crc>_orig.spv dump and the pipeline rows
    bool                fsEyeOrigin = false;   // FS reads set 8 (reconstruction, windows); `original` is unpatched
    bool                fsCamera = false;      // patched by PatchCameraWindowsFS itself
    VkShaderModule      spriteTwin = VK_NULL_HANDLE;   // VS moved by its depth's parallax in the right eye
    VkShaderModule      varyTwin = VK_NULL_HANDLE;  // VS with its clip varyings shifted (VKScreenReadVaryings)
    VkShaderModule      camTwin = VK_NULL_HANDLE;   // FS with the camera-window patch, for a lamp-tile VS
    VkShaderModule      remapTwin = VK_NULL_HANDLE; // CS reading set 8 for the right run's camera (VKComputeRemap)
    VkShaderModule      rayTwin = VK_NULL_HANDLE;   // FS with its ray varyings moved to the surface (VKLightRaysCamera)
    VkShaderModule      rsxTwin = VK_NULL_HANDLE;   // FS rebuilding its position at the left's pixel (rsxPositionTwins)
    VkShaderModule      veloTwin = VK_NULL_HANDLE;  // FS taking the shift off its velocity output (velocityTwins)
    VkShaderModule      glassTwin = VK_NULL_HANDLE; // FS reading the scene behind glass at this pixel (glassTwins)
    VkShaderModule      decalTwin = VK_NULL_HANDLE; // FS rebuilding a box decal at the left's pixel (decalTwins)
    VkShaderModule      tileTwin = VK_NULL_HANDLE;  // FS: tile lists at the left's pixel, marches to this eye's end
    bool                decalVarying = false;       // its screen x comes from a varying its VS must move too
    unsigned            rsxInputs = 0;              // VS: the vertex attributes it reads (flatNoDepthDraws)
    unsigned            ndcVaryings = 0;            // VS outputs that are Position.xy / w (VKShiftNdcVaryings)
    bool                screenRead = false;        // FS reads a texture at a varying's x/w (ReadsScreenAtClipVarying)
    bool                readsFragCoord = false;     // FS decorates BuiltIn FragCoord (the [velo] rows)
    unsigned            posVaryings = 0;            // VS outputs storing gl_Position's own values (PatchSpirv)
    bool                gsPassthrough = false;      // never-emitting GS (NV passthrough): forwards the VS's Position
    bool                unitW = false;              // VS: Position.w is only ever the constant 1 (full-screen passes)
    bool                remapUnitW = false;         // remapTwin reads perspective inputs: unit-w VS pipelines only
};

struct PipelineInfo
{
    VkPipelineLayout    layout = VK_NULL_HANDLE;
    VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    uint64_t            dynDeclared = ~0ull;  // a bit per Dyn it declares dynamic (VKDynByPipeline); all when not known
    uint32_t            coreDynDeclared = ~0u;  // per core VkDynamicState up to stencil ref (staticPipelineState)
    unsigned            rsxInputs = 0;          // its VS's vertex attributes (flatNoDepthDraws)
    // flatNoDepthDraws: depth-off but drawn before last frame's last depth-tested draw: a world sprite, still shifted
    bool                midFrameSprite = false;
    bool                shifted = false;      // a position-writing stage carries the stereo patch
    bool                posUsesMatrix = false;            // position from a camera matrix: constants-patched
    uint32_t            posSet = 0, posBinding = 0, posOffset = 0;
    uint64_t            posMask = 0;      // bit per 16-byte register the position chain multiplies by
    std::vector<uint64_t> storageWrites;  // compute: writable storage buffers, for the replay gate
    bool                countsOnly = false;   // as ShaderModuleInfo's
    // Whether the last submit patched this pipeline's camera range (the replay is recorded before the submit): a served
    // draw binds the sep=0 set, an unserved one keeps the SPIR-V self-shift.
    bool                served = false;
    unsigned            servedApplied = 0, servedSkipped = 0;
    // Failed verdicts in a row: one rejected range must not flip a pipeline's mechanism for a frame.
    unsigned            missStreak = 0;
    // Its shaders' CRCs, for the log rows.
    uint32_t            vsCrc = 0, fsCrc = 0;
    uint32_t            csCrc = 0;                                      // compute: the module's CRC
    bool                remapCS = false;                                // compute: from a remapTwin (per-eye set 8)
    bool                triRefusedNamed = false;                        // screen triangle: its refusal was logged
    int                 depthOp = -1; bool depthWrite = false, colorWrite = true, blend = false;
};

// A buffer descriptor the set holds, kept so the range can be read at submit and moved to a sibling once one exists.
struct UboRef
{
    uint32_t     binding = 0, element = 0;
    bool         dynamic = false;
    bool         uniform = true;                   // false: dynamic storage buffer, kept only for offset order
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, range = 0;
    VkBuffer     shadowBuffer = VK_NULL_HANDLE;    // what the shadow set currently references
};

// A game descriptor pool and the 1:1 mirror its shadows come from, so a pool reset frees them in one call.
struct PoolInfo
{
    VkDescriptorPool mirror = VK_NULL_HANDLE;
    std::unordered_set<VkDescriptorSet> sets;   // this pool's sets, for an O(pool) forget
};

struct DescriptorSetInfo
{
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool      pool = VK_NULL_HANDLE;   // the game's pool
    VkDescriptorSet       shadow = VK_NULL_HANDLE; // right-eye sibling, from our pools
    VkDescriptorPool      shadowPool = VK_NULL_HANDLE;  // where `shadow` came from; null = legacy shadowPools
    // Every set owns a shadow (pools are mirrored); this makes it visible to the replay.
    bool                  stereoAny = false;
    bool                  stereoImages = false;    // holds a view of a doubled image (not just a camera block)
    bool                  stereoStorage = false;   // holds a STORAGE view of a doubled image (a per-eye write target)
    // Bindings the game has written, so a new shadow seeds from those alone;
    // a binding past 63 sets `wideBindings`, which copies all of them.
    uint64_t              writtenMask = 0;
    bool                  wideBindings = false;
    std::vector<UboRef>   ubos;
};

// The descriptor-set map, sharded by handle with a lock per shard (lock order: device, shard). A returned info stays
// valid after the shard unlocks, as Vulkan forbids freeing a set the app still uses.
class SetTable
{
public:
    using Map = std::unordered_map<VkDescriptorSet, DescriptorSetInfo>;
    using Node = Map::node_type;
    DescriptorSetInfo* Find(VkDescriptorSet s)
    {
        Shard& sh = For(s);
        std::shared_lock<std::shared_mutex> g(sh.m);
        auto it = sh.map.find(s);
        return it == sh.map.end() ? nullptr : &it->second;
    }
    // A handle the driver reuses replaces its stale entry, which goes to `dead` for the caller to free unlocked.
    void Insert(Node&& node, std::vector<Node>& dead)
    {
        Shard& sh = For(node.key());
        std::lock_guard<std::shared_mutex> g(sh.m);
        auto it = sh.map.find(node.key());
        if (it != sh.map.end()) dead.push_back(sh.map.extract(it));
        sh.map.insert(std::move(node));
    }
    void Extract(VkDescriptorSet s, std::vector<Node>& dead)
    {
        Shard& sh = For(s);
        std::lock_guard<std::shared_mutex> g(sh.m);
        auto it = sh.map.find(s);
        if (it != sh.map.end()) dead.push_back(sh.map.extract(it));
    }
    template <class F> void ForEach(F f)
    {
        for (Shard& sh : shards) { std::lock_guard<std::shared_mutex> g(sh.m); for (auto& kv : sh.map) f(kv.first, kv.second); }
    }
    template <class P> void ExtractIf(P pred, std::vector<Node>& dead)
    {
        for (Shard& sh : shards)
        {
            std::lock_guard<std::shared_mutex> g(sh.m);
            for (auto it = sh.map.begin(); it != sh.map.end();)
            {
                auto next = std::next(it);
                if (pred(it->second)) dead.push_back(sh.map.extract(it));
                it = next;
            }
        }
    }
private:
    struct Shard { std::shared_mutex m; Map map; };
    static const size_t kShards = 64;
    Shard shards[kShards];
    Shard& For(VkDescriptorSet s) { return shards[(((uint64_t)s >> 4) * 0x9E3779B97F4A7C15ull) >> 58]; }
};

struct DescriptorUpdateTemplateInfo
{
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineBindPoint   bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    uint32_t              set = 0;
    bool                  pushDescriptors = false;
};

struct WeaveState;                       // Weave.cpp (D3D11 interop, per swapchain)
struct WeaveDevice;                      // Weave.cpp (D3D11 device + SR weaver, per device)

struct SwapchainInfo
{
    VkSwapchainCreateInfoKHR ci = {};    // pNext dropped
    HWND                     hwnd = nullptr;
    std::vector<VkImage>     images;
    // Composite scratch: one command buffer + fence per swapchain image.
    std::vector<VkCommandBuffer> cmds;
    std::vector<VkFence>         fences;
    std::vector<VkSemaphore>     done;
    VkImage        scratch = VK_NULL_HANDLE;     // left copy, the blit source
    VkDeviceMemory scratchMem = VK_NULL_HANDLE;
    VkCommandPool  pool = VK_NULL_HANDLE;
    uint32_t       cmdFamily = UINT32_MAX;       // the queue family `cmds` and the weave's were allocated for
    WeaveState*    weave = nullptr;
};

struct CmdState;                         // CommandBuffer.cpp

// Layer CPU time per area (QPC ticks, driver calls excluded where the hook can pause) and memory the layer adds,
// reported with the frame stats; atomics, as games record on several threads.
struct PerfCounters
{
    std::atomic<long long> draws{0}, binds{0}, replay{0}, descriptors{0}, descWait{0}, descCreate{0}, constants{0}, composite{0};
    std::atomic<long long> descLookup{0}, descWrite{0};   // the two halves of the descriptor path either side of create
    std::atomic<long long> descFree{0};                   // pool reset / set free
    // Time `lock` is HELD, not waited for: the serialised critical path.
    std::atomic<long long> descHeld{0}, constHeld{0};
    // Exclusive holds of `lock` on the descriptor allocate / free paths, which descriptor writers wait behind.
    std::atomic<long long> allocHeld{0}, freeHeld{0};
    // ConstantsSubmit and MirrorWrites: the wait for the device lock, then the patch pass under the constants lock.
    std::atomic<long long> constWait{0}, constApply{0}, descWaitW{0};
    // constApply per range: the uncached read of the game's block, the camera math, the key lookup, the GPU record.
    std::atomic<long long> constRead{0}, constMath{0}, constKey{0}, constRec{0};
    std::atomic<long long> weaveA{0}, weaveB{0}, weaveC{0};
    std::atomic<long long> vramAdded{0}, vramGame{0};   // bytes: sibling/mirror allocations, game allocations
    long long lastPresent = 0;
    std::vector<float> frameMs;                          // one per present since the last report
};

// Pixels cropped off one edge of both eyes before compositing: the right eye's far field moves by `sep` NDC
// (width/2 px each), leaving that much of one edge undrawn (the right one when sep is negative). `mult` is VKEdgeCrop.
inline int32_t EdgeCropPx(float sep, int32_t width, float mult)
{
    if (mult <= 0.f || width <= 0) return 0;
    const float s = sep < 0.f ? -sep : sep;
    int32_t px = (int32_t)(s * (float)width * 0.5f * mult + 0.5f);
    if (px < 0) px = 0;
    if (px > width / 4) px = width / 4;   // a runaway sep must not eat the frame
    return px;
}

// The source columns [x0, x1) the side-by-side blits show of each eye: EdgeCropPx off the left edge, or off the right
// one under a negative sep. The depth assist lays its statistics out on the same span.
inline void EdgeCropSpan(float sep, int32_t width, float mult, int32_t* x0, int32_t* x1)
{
    const int32_t crop = EdgeCropPx(sep, width, mult);
    *x0 = sep < 0.f ? 0 : crop;
    *x1 = sep < 0.f ? width - crop : width;
}

// DeviceData::cameraZRow: m22 in the low 32 bits, m23 in the high; 0 is none (m23 is never 0 in a projection).
inline uint64_t PackZRow(float m22, float m23)
{
    uint32_t a, b;
    memcpy(&a, &m22, 4); memcpy(&b, &m23, 4);
    return ((uint64_t)b << 32) | a;
}
inline bool UnpackZRow(uint64_t v, float* m22, float* m23)
{
    if (!v) return false;
    const uint32_t a = (uint32_t)v, b = (uint32_t)(v >> 32);
    memcpy(m22, &a, 4); memcpy(m23, &b, 4);
    return *m23 != 0.f;
}

inline long long PerfNow() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
inline double PerfMs(long long ticks) { static LARGE_INTEGER f = [] { LARGE_INTEGER v; QueryPerformanceFrequency(&v); return v; }(); return ticks * 1000.0 / (double)f.QuadPart; }

struct PerfScope
{
    std::atomic<long long>& acc;
    long long t0, held = 0;
    explicit PerfScope(std::atomic<long long>& a) : acc(a), t0(PerfNow()) {}
    void pause() { held += PerfNow() - t0; }
    void resume() { t0 = PerfNow(); }
    ~PerfScope() { acc.fetch_add(held + (PerfNow() - t0), std::memory_order_relaxed); }
};

// The stereo values a frame renders with: S3DAPI's frame record (wiz3d::stereo::Snapshot, right eye only) taken once
// per present by StereoParamsUpdate. The vertex shift, the constants path and the fragment and compute patches all read
// this one copy (StereoValuesNow), so they cannot disagree within a frame. The left eye is the game's camera.
struct StereoValues
{
    float sep = 0.f;           // e: the right eye's clip separation, 2 * separation; 0 while stereo is off
    float conv = 0.f;          // c: the convergence rendered with (the published depth-assist one, else the preset's), either sign
    float convManual = 0.f;    // the active preset's own convergence
    float p00 = 0.f;           // the camera x scale `eye` divides by: the detected camera's, else VKSeparationScale; 0 for none
    float eye = 0.f;           // e * c / p00: the right camera's view-space offset along camera right; 0 when p00 is 0
    float budget = 0.f;        // the auto-convergence budget
    int   depthAssist = 0;     // DepthAssistMode of the active preset
    bool  active = false;      // stereo on

    // The right camera's offset for a projection of x scale projP00: e * c / P00. 0 for a P00 that is not positive,
    // where a site skips its world-space edit (the forward shift still applies).
    float Eye(float projP00) const { return projP00 > 0.f ? sep * conv / projP00 : 0.f; }
};

struct DeviceData
{
    VkDevice                   device = VK_NULL_HANDLE;
    VkPhysicalDevice           physDev = VK_NULL_HANDLE;
    InstanceData*              inst = nullptr;
    PFN_vkGetDeviceProcAddr    nextGDPA = nullptr;
    PFN_vkSetDeviceLoaderData  setLoaderData = nullptr;   // the loader's, for StampCommandBuffers
    VkPhysicalDeviceProperties props = {};
    VkPhysicalDeviceMemoryProperties memProps = {};
    VkExtent2D                 bbSize = {};        // last created swapchain extent
    unsigned                   frames = 0;         // presents seen
    bool                       stereoEnabled = false;
    std::vector<RetiredImage>  retiredImages;   // guarded by `lock`, drained per present
    unsigned                   swapImages = 0;  // frames in flight cannot exceed this
    // Storage buffers a compute dispatch writes and needs a sibling for (the gate refuses it until then); `lock`.
    std::vector<VkBuffer>      pendingBufferSiblings;
    struct OsdState*           osd = nullptr;         // the on-screen display (OSDRendererVK.cpp); `lock`
    struct CompositeComputeState* compositeCompute = nullptr;   // compute composite (CompositeCompute.cpp); `lock`. Lazy-init on first dispatch.
#define X(name) PFN_vk##name name = nullptr;
    WIZ3D_VK_DEVICE_FUNCS(X)
    WIZ3D_VK_OPTIONAL_DEVICE_FUNCS(X)
#undef X

    // Generation counters let hot hooks cache lookups without the lock: cmdGen bumps when a command buffer's state is
    // freed, objGen when a pipeline or pipeline layout is destroyed (handles may be reused).
    std::atomic<uint64_t> cmdGen{1}, objGen{1};

    // Guards every map below. Shared only in MirrorWrites (the app synchronises updates of a set, so its per-set
    // writes race with nothing) and where noted.
    std::shared_mutex lock;
    std::unordered_map<VkImage, ImageInfo>                      images;
    std::unordered_map<VkImageView, ImageViewInfo>              views;
    std::unordered_map<VkFramebuffer, FramebufferInfo>          framebuffers;
    std::unordered_map<VkDeviceMemory, MemoryInfo>              memory;
    std::unordered_map<VkBuffer, BufferInfo>                    buffers;
    std::unordered_map<VkDescriptorSetLayout, DescriptorSetLayoutInfo> setLayouts;
    std::unordered_map<VkPipelineLayout, PipelineLayoutInfo>    pipelineLayouts;
    std::unordered_map<VkPipeline, PipelineInfo>                pipelines;
    std::unordered_map<VkShaderModule, ShaderModuleInfo>        shaderModules;
    // 0.4.4 ShaderHunterVK: VK_EXT_shader_object maps VkShaderEXT -> (crc,
    // stage). shader_object bypasses pipelines; CmdBindShadersEXT stashes
    // the per-stage CRCs on CmdState so NoteDraw can key the cycle, exactly
    // as CmdBindPipeline does for the pipeline path. Stereo-rendering
    // support for shader_object is a separate (larger) follow-up.
    std::unordered_map<VkShaderEXT, std::pair<uint32_t, VkShaderStageFlagBits>> shaderObjects;
    SetTable                                                    sets;    // its own locks, not `lock`
    std::unordered_map<VkDescriptorPool, PoolInfo>              pools;
    std::mutex                                                  poolSetsLock;   // PoolInfo::sets under a shared lock
    std::unordered_map<VkDescriptorUpdateTemplate, DescriptorUpdateTemplateInfo> templates;
    std::unordered_map<VkSwapchainKHR, SwapchainInfo>           swapchains;
    std::unordered_map<VkCommandBuffer, CmdState*>              cmdStates;
    std::unordered_map<VkCommandBuffer, VkCommandPool>          cmdPools;

    // Stereo parameter block (StereoParams.cpp)
    VkDescriptorSetLayout stereoSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout emptySetLayout = VK_NULL_HANDLE;
    VkDescriptorPool      stereoPool = VK_NULL_HANDLE;
    VkDescriptorSet       stereoSetLeft = VK_NULL_HANDLE;   // sep = 0
    VkDescriptorSet       stereoSetRight = VK_NULL_HANDLE;  // sep = s
    VkDescriptorSet       stereoSetRightNoShift = VK_NULL_HANDLE;  // sep = 0, eye = e: right-eye draws the replay pins
    VkDescriptorSet       stereoSetRightFar = VK_NULL_HANDLE;      // conv = 0: right-eye draws at the far plane (infinity)
    VkBuffer              stereoBuffer = VK_NULL_HANDLE;
    VkDeviceMemory        stereoMemory = VK_NULL_HANDLE;
    float*                stereoMapped = nullptr;
    VkDeviceSize          stereoStride = 256;
    float                 lastSep = 0.f, lastConv = 0.f, lastEye = 0.f;   // the latest values written for the stereo buffer
    // This frame's StereoValues, and what the frame being presented was drawn with: the stereo buffer's values at the
    // present (a change waits for a frame start, StereoParamsFlush), the other members this frame's.
    std::mutex            stereoValuesLock;
    StereoValues          stereoNow, stereoPresented;
    // After init the stereo buffer is written in each graphics queue's own timeline, ahead of that queue's first submit
    // that starts a frame after a change (StereoParamsFlush), never by the CPU under work in flight: a frame's
    // shader-path reads then see the snapshot its constants path was patched with at submit. Members 0-4 of each set's
    // block; under stereoValuesLock.
    struct StereoBlockWrite { uint32_t offset; float v[5]; };
    std::vector<StereoBlockWrite> stereoWrites;
    StereoValues          stereoGenValues;                     // the values stereoWrites hold
    StereoValues          stereoBufferValues;                  // the values the buffer last received (init's, or a queue's write)
    uint64_t              stereoGen = 0;                       // bumps with each new stereoWrites
    std::unordered_map<VkQueue, uint64_t> stereoFlushed;       // the stereoGen each queue last wrote
    bool                  stereoGpuWrites = false;             // init has written the buffer from the CPU
    // Frame starts (StereoParamsFlush), under frameStartLock: this present's stereo draws per doubled depth image, the
    // image with the most in each of the last kSceneDepths presents (the scene's depth; an emulator alternates two),
    // and the present count at the last submit (any queue's: they share the buffer) that cleared one of those.
    static constexpr uint32_t kSceneDepths = 8;
    struct SceneDraws { VkImage image; unsigned draws; };
    std::mutex            frameStartLock;
    std::vector<SceneDraws> sceneDraws;
    VkImage               sceneDepths[kSceneDepths] = {};
    uint32_t              sceneDepthNext = 0;
    uint32_t              frameStartAt = UINT32_MAX;           // UINT32_MAX: none yet
    // The same lock: which submits may change the values (FrameStarts.h), the rule in force (a FrameStarts::Rule,
    // logged as it changes), the changes each rule let through since the last [stereo N] line, and the trace runs.
    FrameStarts           frameStarts;
    int                   frameStartMode = -1;
    uint32_t              startWrites[4] = {};
    uint32_t              startStatsAt = 0;                    // the present count at the last [stereo N] line
    uint32_t              startTraceLeft = 0;                  // presents left in the running trace
    uint32_t              startTraceAt = 0;                    // the present count the next run starts at, 0: none due
    uint32_t              startTraceRuns = 0, startSplitTraces = 0;
    std::string           startWriteLine;                      // the depth events of the last submit the values changed ahead of
    uint32_t              startWriteFrame = 0;
    int                   startWriteRule = 0;
    std::atomic<unsigned> stereoHeldSubmits{0};                // submits that kept the old values for a frame start (any lock)
    // widthSets: right-eye sets per viewport width, member 5 = half of it; the other sets hold 0 there, which leaves
    // those shaders' position alone.
    static constexpr uint32_t kWidthSets = 8;
    uint32_t              stereoWidths[kWidthSets] = {};
    uint32_t              stereoWidthCount = 0;
    VkDescriptorSet       stereoWidthRight[kWidthSets] = {};
    VkDescriptorSet       stereoWidthNoShift[kWidthSets] = {};
    std::mutex            stereoWidthLock;
    // flatNoDepthDraws, lock held: sprite-shaped depth-off pipelines since the last depth-tested draw (NoteSpriteOrder)
    std::vector<VkPipeline> spritesPending;
    // portalScissor, lock held: small scissors whose first draw cut a depth hole, this frame or the last.
    struct RsxPortal { VkRect2D rc = {}; unsigned frame = ~0u; };
    RsxPortal rsxPortals[4];
    uint32_t rsxPortalNext = 0;
    // readColorBuffers, lock held, per reloaded shape: whose read-back a reload holds, measured on the left
    // (RcbFrameEnd), and the right image at read-backs when that is another target's.
    struct RcbStash
    {
        static constexpr int kSlots = 3;
        static constexpr uint32_t kProbes = 32;
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint64_t reads = 0;                 // read-backs of the CPU's input, numbered from 1
        uint64_t reloads = 0;
        VkImage readFrom[kSlots] = {};      // by number % kSlots
        VkImage img[kSlots] = {};
        VkDeviceMemory mem[kSlots] = {};
        uint64_t slotRead[kSlots] = {};
        bool wantSlots = false;
        int source = -1;                    // 0: reload holds its own read-back, 1: another's; -1 (as 0): unmeasured
        int votedSource = -1, votes = 0;
        unsigned lastReload = ~0u;
        bool cpuIsFilter = false;           // the CPU's frame is its source but for edges: both eyes keep their own
        unsigned filterPasses = 0;
        bool averageLogged = false;
        struct Probe { unsigned frame = ~0u; uint64_t read = 0, reloadNo = 0; VkImage image = VK_NULL_HANDLE; bool reload = false, checked = false; };
        Probe probes[kProbes];
        uint32_t probeNext = 0;
        VkBuffer probeBuf = VK_NULL_HANDLE;
        VkDeviceMemory probeMem = VK_NULL_HANDLE;
        const uint8_t* probeMap = nullptr;
        bool probeFailed = false;
        VkImage mid = VK_NULL_HANDLE, low = VK_NULL_HANDLE;   // RcbMatchScale's road to the left's 1x
        VkDeviceMemory midMem = VK_NULL_HANDLE, lowMem = VK_NULL_HANDLE;
        uint32_t lowW = 0, lowH = 0;
    };
    std::vector<RcbStash> rcbStashes;
    // Binding 1: uint[8] the camera-window fragment shaders count their right-eye tests into (CameraWindows.cpp).
    VkBuffer              camCounterBuffer = VK_NULL_HANDLE;
    VkDeviceMemory        camCounterMemory = VK_NULL_HANDLE;
    uint32_t*             camCounters = nullptr;
    bool                  fragmentAtomics = false;   // the game enabled fragmentStoresAndAtomics

    // Shadow descriptor pools (Descriptors.cpp); shadowLock serialises pool
    // allocation so shadows are created without holding `lock`.
    std::vector<VkDescriptorPool> shadowPools;
    std::mutex shadowLock;

    // Constant mirrors carried by the GPU (Constants.cpp): a CPU copy of ReBAR uniform memory crosses PCIe uncached.
    struct XferRing
    {
        VkCommandPool                pool = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> cbs;
        std::vector<VkFence>         fences;
        size_t                       next = 0;
    };
    std::unordered_map<uint32_t, XferRing> xferRings;   // by queue family
    std::mutex xferLock;

    // Constants path (Constants.cpp). cameraActive: a camera block is being
    // rewritten for the right eye, so the shader shift is switched off.
    struct Constants* constants = nullptr;
    std::atomic<bool> cameraActive{false};
    // (layout, binding) keys whose range holds a camera block: under `lock`, for the descriptor path, which must never
    // take the constants mutex (a submit holds it across thousands of copies).
    std::unordered_set<uint64_t> cameraKeys;
    // Camera projection _11 (the x scale) from the constants path: the P00 the next snapshot's eye offset divides by.
    std::atomic<float> cameraP11{0.f};
    // The same camera's depth row as depth = m22 + m23 / w (PackZRow); 0 until a projection is found. The depth source
    // maps stored depth to distance with it.
    std::atomic<uint64_t> cameraZRow{0};
    // Keys the constants path has given up on: the descriptor path stops recording their ranges.
    std::unordered_set<uint64_t> deadKeys;
    // unpatchedKeys: keys holding a full-screen draw's position matrix that skips its claim, and keys any draw claimed;
    // a skip-only position key reads the game's buffer in the right eye. Guarded by `lock`.
    std::unordered_set<uint64_t> skipPosKeys, claimedKeys;
    std::unordered_set<uint64_t> repointKeys;   // claimed position keys whose cached bindings are re-pointed
    std::unordered_set<uint64_t> claimMirrorKeys;   // claimMirror: claimed keys whose right sets read the claim sibling
    // binding -> byte offset -> vertex shaders whose Position chain loads a matrix there
    std::unordered_map<uint32_t, std::unordered_map<uint32_t, unsigned>> positionUse;
    // binding -> matrices the register scan cannot see (stride != 16)
    std::unordered_map<uint32_t, std::vector<BlockMatrix>> packedMatrices;
    // Same bindings as a 256-bit set, so the constants path tests each storage range without a hash lookup.
    uint64_t packedBindingMask[4] = {};

    // Composite (Composite.cpp)
    std::unordered_map<uint32_t, VkCommandPool> presentPools;   // by queue family
    std::unordered_map<VkQueue, uint32_t>       queueFamilies;
    std::vector<VkQueueFamilyProperties>        familyProps;    // a game may present from a family with no graphics
    std::vector<uint32_t>                       createdFamilies;   // the families the game made queues in, once each
    bool          externalMemoryWin32 = false;     // VK_KHR_external_memory_win32 enabled
    bool          externalSemaphoreWin32 = false;  // VK_KHR_external_semaphore_win32 enabled (VKWeaveGpuSync)
    bool          dedicatedImageAliasing = false;  // VK_NV_dedicated_allocation_image_aliasing enabled
    bool          memoryBudget = false;            // VK_EXT_memory_budget enabled (issue #56: dynamic VRAM-aware mirror cap)
    bool          descriptorBuffers = false;       // VK_EXT_descriptor_buffer enabled: no descriptor set may go into the game's command buffers
    WeaveDevice*  weave = nullptr;

    // Per-frame diagnostics
    unsigned statStereoPasses = 0, statMonoPasses = 0, statShadowSets = 0, statSecondaryPasses = 0,
             statEyeBinds = 0, statUnpatchedDraws = 0;
    std::atomic<unsigned> statReplayDraws{0}, statReplayDispatch{0};   // added by every replaying thread
    unsigned statShadersPatched = 0, statShadersSkipped = 0, statImagesDoubled = 0, statVSReverted = 0, statAliases = 0, statMirrors = 0;
    unsigned statConstantsShaders = 0;    // served by patching their matrix per draw instead of self-shifting
    unsigned statFsEyeOrigin = 0, statFsProducts = 0;   // fragment modules / reconstructions given eye*right
    unsigned statFsCamera = 0, statFsCameraWindows = 0; // fragment modules / matrix windows given the camera test
    unsigned statPosVaryingShaders = 0;                 // position stages whose clip varyings shift with gl_Position
    unsigned statPrevClipShaders = 0;                   // vertex stages whose previous-frame clip varying shifts too
    unsigned statRemapShaders = 0, statRemapRight = 0;  // VKComputeRemap: modules with a twin / right runs on set 8
    struct TileState* tiles = nullptr;                  // KytyTiles.cpp: the right eye's tile lists
    unsigned statSpritePipes = 0;                       // pipelines given a sprite VS's parallax twin
    unsigned statSkipStereoSwapped = 0;                 // 0.4.4: stage modules swapped to .original for <ShaderPatch><SkipStereo/></ShaderPatch> entries
    unsigned statShaderObjectsCreated = 0;              // 0.4.4: VK_EXT_shader_object shaders seen (includes BINARY; ones without SPIR-V still counted)
    unsigned statRtPipelines = 0;                       // 0.4.4: RT pipelines (vkCreateRayTracingPipelinesKHR) seen -- stages captured via HunterNoteSpirv
    // 0.4.5 DLSS-SR per-eye MV twin (NgxVK.cpp). Lazily sized to the game's MV image; a single scratch per device is
    // enough because at most 1-2 DLSS features run per frame and they share MV shape within a scene.
    VkImage         dlssMvTwinImg  = VK_NULL_HANDLE;
    VkDeviceMemory  dlssMvTwinMem  = VK_NULL_HANDLE;
    VkImageView     dlssMvTwinView = VK_NULL_HANDLE;
    VkFormat        dlssMvTwinFmt  = VK_FORMAT_UNDEFINED;
    uint32_t        dlssMvTwinW = 0, dlssMvTwinH = 0;
    unsigned        statMvTwinDispatched = 0;
    std::atomic<bool> shadGtHudPhase{false};   // flatUiPasses: from the first display-format pass to the final copy
    // Attachment layouts per render pass (lock held).
    std::unordered_map<VkRenderPass, std::vector<VkAttachmentDescription>> renderPassAtts;
    // Render passes with an attachment whose stencil layouts differ from its depth ones (lock held): renderPassAtts
    // holds the depth aspect's only.
    std::unordered_set<VkRenderPass> separateStencilPasses;
    // Scene depth for the depth assist and the crosshair (DepthSourceVK.cpp). depthWanted: set at each present when a
    // depth assist or the laser sight is on and a depth map is known; the passes do nothing for it otherwise.
    struct DepthSource* depthSource = nullptr;
    std::atomic<bool> depthWanted{false};
    std::atomic<unsigned> depthRecordsOpen{0};   // reductions recorded and not yet seen submitted: the submit looks for them
    unsigned statScreenReadFs = 0, statScreenReadPipes = 0;   // FS reading the screen at a clip varying / their pipes
    // Dynamic rendering (Vulkan 1.3 core): passes begun, replayed, kept mono, mono because only
    // some attachments are doubled, mono because suspended/resumed across command buffers.
    unsigned statDynRendering = 0, statDynStereo = 0, statDynMono = 0, statDynMixed = 0, statDynSuspended = 0;
    // Buffer twins (StereoBuffers.cpp, VKBufferTwins). Texel views of twinned buffers get twin views.
    struct BufferViewInfo { VkBufferViewCreateInfo ci; VkBufferView twin; };
    std::unordered_map<VkBufferView, BufferViewInfo> bufferViews;   // guarded by `lock`
    // The right run's writes to a small buffer with no twin (GDS, CPU-visible) go to a seeded scratch slot.
    VkBuffer scratchBuffer = VK_NULL_HANDLE;
    VkDeviceMemory scratchMemory = VK_NULL_HANDLE;
    VkDeviceSize scratchHead = 0;                              // guarded by `lock`
    unsigned statTwins = 0, statTwinFailures = 0, statSparseBindsMirrored = 0;   // live / failed / per window
    unsigned long long twinBytes = 0;
    unsigned statRightDispatches = 0, statScratchSlots = 0, statUntwinnedWrites = 0;   // per window
    unsigned statIndirectFromLeft = 0;                         // per window: right indirect draws, left's buffers
    // Twinned storage ranges a right run wrote, by frame (lock): an indirect dispatch's args there are the right's own.
    struct RightWrite { VkBuffer buffer; VkDeviceSize offset, size; uint64_t frame; };
    std::vector<RightWrite> rightWrites;
    unsigned statTwinArgs = 0;                                 // per window: right indirect dispatches on twin args
    // VKIndirectFromLeft=2: VS seen drawing the left's particles indirectly; their direct draws do too (lock).
    std::unordered_set<uint32_t> fromLeftVs;
    // Lock held: from-left draws' set layouts, whose shadows keep the left's buffers.
    std::unordered_set<VkDescriptorSetLayout> leftBufferSetLayouts;
    unsigned statDirectFromLeft = 0;                           // per window
    unsigned statGameDraws = 0, statGameDrawsInStereoPass = 0;
    // Per window: mesh-task draws (passed through, never replayed), pipelines with a mesh stage, and pipelines
    // whose SPIR-V never reached CreateShaderModule (maintenance5 inline code, pipeline binaries).
    unsigned statMeshDraws = 0, statMeshPipelines = 0, statUnseenPipelines = 0;
    // The game's conditional rendering (occlusion verdicts): begins, and those inside a recorded pass.
    unsigned statCondBegins = 0, statCondInPass = 0;
    // VKOcclusionBothEyes: each occlusion pool's twin the right eye's replay counts into (lock held);
    // `begun` marks the slots it began since their reset.
    struct OccTwin { VkQueryPool twin = VK_NULL_HANDLE; uint32_t count = 0; std::unique_ptr<std::atomic<uint8_t>[]> begun; };
    std::unordered_map<VkQueryPool, OccTwin> occTwins;
    // Per window: occlusion segments recorded in stereo passes, begun in the right replay, slots read back, read slots
    // the left counted 0 and the right did not, and GPU copies of an occlusion pool (not summed).
    std::atomic<unsigned> statOccRecorded{ 0 }, statOccRight{ 0 }, statOccReads{ 0 }, statOccRightOnly{ 0 }, statOccGpuCopies{ 0 };
    // Per window: time the read hook adds on the game's thread (twin read and sum), and twin slots waited for.
    std::atomic<long long> occReadTicks{ 0 };
    std::atomic<unsigned> statOccWaits{ 0 };
    // Per window: copies out of a doubled image into a buffer and buffer copies into one (with buffer twins off both
    // eyes then get the buffer's left-eye bytes), and right-eye bindings that kept a doubled image's left view.
    unsigned statDoubledToBuffer = 0, statBufferToDoubled = 0;
    std::atomic<unsigned> statLeftInRight{0};
    std::unordered_map<VkImage, unsigned> bufferToDoubledImages;   // lock held
    // Allocation census: what the game asks the driver for versus what we add.
    unsigned statGameAllocs = 0, statDedicatedAllocs = 0, statSibAllocs = 0;
    unsigned long long statGameAllocBytes = 0, statSibAllocBytes = 0;
    unsigned statScopedRanges = 0, statScopedSkipped = 0;   // ranges patched for a consuming draw / never claimed
    unsigned statUnshiftedDraws = 0;          // right-eye draws through a pipeline with no patched stage
    unsigned statSmallUnshift = 0;            // replay draws forced to sep=0 by the <=6-vertex rule
    unsigned statOffAspectDraws = 0;          // replay draws on the sep=0 set: the pass target is off-aspect
    // screenTriangles: right-eye draws given the game's own camera set, and those left on the shadow (a doubled image
    // in the set, or its bind not known); added under the shared lock.
    std::atomic<unsigned> statScreenTriLeft{0}, statScreenTriRefused{0};
    // Replay draws of matrix-positioned pipelines by who carried the eye: the patched constants (sep=0 bound),
    // or the self-shift where the last submit did not patch the range.
    unsigned statServedDraws = 0, statFallbackDraws = 0;
    std::atomic<unsigned> statReplayShadowed{0}, statReplayUnshadowed{0}, statReplayUnknownSet{0};   // replay set binds
    // Constant data paths the layer can see (per report window)
    unsigned statInlineBlocks = 0, statInlineBytes = 0, statPushConst = 0, statPushConstBytes = 0, statUpdateBuf = 0, statUpdateBufBytes = 0, statPushSets = 0;
    // Bumped under the SHARED lock, so they must be atomic.
    std::atomic<unsigned> statDescWrites{0}, statDescCalls{0};
    unsigned statTemplateCalls = 0;
    PerfCounters perf;
};

// Dispatchable handles all start with the loader's dispatch pointer, the key layers find their per-object data by.
inline void* DispatchKey(const void* dispatchable) { return *(void* const*)dispatchable; }

InstanceData* FindInstance(const void* dispatchable);
DeviceData*   FindDevice(const void* dispatchable);
extern std::atomic<uint64_t> g_deviceGen;          // bumps when a device is destroyed

PFN_vkVoidFunction LayerGetInstanceProcAddr(VkInstance instance, const char* pName);
PFN_vkVoidFunction LayerGetDeviceProcAddr(VkDevice device, const char* pName);

struct HookEntry { const char* name; PFN_vkVoidFunction fn; };
#define WIZ3D_HOOK(name) { "vk" #name, (PFN_vkVoidFunction)&Hook_##name }

// Hook tables contributed by each module (terminated by a null name).
extern const HookEntry g_resourceHooks[];
extern const HookEntry g_descriptorHooks[];
extern const HookEntry g_commandHooks[];
extern const HookEntry g_pipelineHooks[];
extern const HookEntry g_swapchainHooks[];

// Module entry points
bool StereoParamsInit(DeviceData* d);
void StereoParamsDestroy(DeviceData* d);
void StereoParamsUpdate(DeviceData* d);              // once per frame presented (FgNewFrame): take the frame's StereoValues, queue the stereo buffer's write
// Before a submit of `cbs` on `queue` (lock NOT held): writes the stereo buffer ahead of it in that queue's timeline
// when the queue has not written the latest values yet and the submit may start a frame (see StereoParams.cpp).
// Graphics queues only. *written (when given): the values the submit's shader-path reads see (the shift the buffer
// holds, the other members StereoValuesNow's), which its constants path is patched with too.
void StereoParamsFlush(DeviceData* d, VkQueue queue, uint32_t cbCount, const VkCommandBuffer* cbs, StereoValues* written = nullptr);
// A stereo pass of a primary command buffer drew `draws` draws into the doubled depth image `depth` (EndPass).
void StereoNoteSceneDraws(DeviceData* d, VkImage depth, unsigned draws);
void StereoForgetImage(DeviceData* d, VkImage image);  // the game destroys it
// The doubled depth images these command buffers clear (a stereo pass that begins with CLEAR or clears all of its
// depth, vkCmdClearDepthStencilImage). Lock NOT held.
// The doubled-depth events of these command buffers in command order (FrameStarts.h), sizes filled in.
void CmdStateDepthEvents(DeviceData* d, uint32_t count, const VkCommandBuffer* cbs, std::vector<DepthEvent>& out);
// A command buffer and fence from the queue family's transfer ring (Constants.cpp), fence reset; false when none.
bool AcquireXfer(DeviceData* d, uint32_t family, VkCommandBuffer* outCb, VkFence* outFence);
StereoValues StereoValuesNow(DeviceData* d);         // the values this frame renders with
StereoValues StereoValuesPresented(DeviceData* d);   // the values the frame now being presented was drawn with
VkDescriptorSet StereoSetForWidth(DeviceData* d, VkDescriptorSet set, uint32_t width);
uint32_t FindMemoryType(DeviceData* d, uint32_t typeBits, VkMemoryPropertyFlags want, uint32_t preferred);

// The vertex patch (SpirvPatch.cpp): gl_Position shifts for the right eye; with no rule set, its clip varyings
// follow the switches.
struct SpirvRules
{
    bool spriteShift = false;      // a w == 1 sprite moves by its depth's parallax instead (EmitSpriteShift)
    int  spriteVarying = -1;       // ... and this output varying with it; -1 none
    bool forceVaryings = false;    // clip varyings shift as for a screen-reading FS (the VS twin)
    bool screenUv = false;         // screen-uv varyings, k * (x / w) + c, take x after the shift
    bool depthSprites = false;     // w == 1 sprites tested against depth move by their own depth's parallax
};
struct SpirvCounts
{
    unsigned posVaryings = 0;      // outputs storing gl_Position's own values
    unsigned prevClip = 0;         // previous-frame clip varyings
    unsigned ndcVaryings = 0;      // xy / w and projected varyings
    unsigned screenUvMoved = 0;    // screen-uv products
    unsigned depthSpriteInputs = 0;   // inputs a depth sprite reads moved (its position first)
};
bool PatchSpirv(const uint32_t* code, size_t words, const SpirvRules& rules, std::vector<uint32_t>& out, const char** reason,
                spv::ExecutionModel* model, SpirvCounts* counts = nullptr);
// Uniform-block members a vertex shader multiplies into gl_Position (SpirvPatch.cpp).
struct PositionUse { uint32_t set, binding, offset; bool matrix; int depth; };
bool AnalyzePositionChain(const uint32_t* code, size_t words, std::vector<PositionUse>& out);
void AnalyzeStorageWrites(const uint32_t* code, size_t words, std::vector<uint64_t>& out, bool* counts);

void AnalyzeBlockMatrices(const uint32_t* code, size_t words, std::vector<BlockMatrix>& out);
// The fragment / compute stereo patchers of FsPatch.cpp and CameraWindows.cpp are declared in FsPatch.h.

// VKLightRaysCamera: a light-volume FS's camera and light-space rays (each times the linear depth it samples at its
// screen-position varying) moved to the right eye's surface, using the camera block of its depth constants.
bool PatchLightRaysFS(const uint32_t* code, size_t words, uint32_t stereoSet, std::vector<uint32_t>& out, unsigned* rays, unsigned* uses);
// rsxPositionTwins (RsxPosition.cpp): an FS's P = col*wpos.x + ..., P/P.w moved to the left's pixel for its surface.
bool PatchRsxPositionFS(const uint32_t* code, size_t words, uint32_t stereoSet, std::vector<uint32_t>& out, unsigned* divides);
bool PatchVelocityFS(const uint32_t* code, size_t words, uint32_t stereoSet, std::vector<uint32_t>& out, bool skipUnitW, float unitWEps);
bool PatchGlassFS(const uint32_t* code, size_t words, uint32_t stereoSet, std::vector<uint32_t>& out, unsigned* sites);
bool PatchDecalFS(const uint32_t* code, size_t words, uint32_t stereoSet, std::vector<uint32_t>& out, unsigned* rows, bool* fromVarying);

unsigned CountRsxVertexInputs(const uint32_t* code, size_t words);
void SpriteFrameEnd(DeviceData* d);
void RcbFrameEnd(DeviceData* d);
// FMul+FAdd pairs back to Fma.
bool FuseUnfusedMad(const uint32_t* code, size_t words, std::vector<uint32_t>& out, unsigned* fused);
uint64_t DynDeclaredMask(const VkPipelineDynamicStateCreateInfo* ci);
bool PatchShaftFS(const uint32_t* code, size_t words, bool blur, uint32_t stereoSet, std::vector<uint32_t>& out);
bool ReadsScreenAtClipVarying(const uint32_t* code, size_t words);

void DrainRetiredImages(DeviceData* d);   // frees siblings the GPU has finished with
void DrainPendingBufferSiblings(DeviceData* d);   // creates the siblings the compute gate asked for
void ShadowPoolsDestroy(DeviceData* d);
VkDescriptorSet ShadowSetFor(DeviceData* d, VkDescriptorSet set);   // lock held
// Lock NOT held; returns the stale sets found (forced: those re-pointed anyway).
unsigned RepointLearnedSets(DeviceData* d, bool apply, unsigned* forced);
bool BufferSibling(DeviceData* d, VkBuffer buf, VkBuffer* sibling);  // lock held; true when buf has one
bool BufferClaimSibling(DeviceData* d, VkBuffer buf, VkBuffer* sibling);   // lock held; claimMirror's second sibling
// This (layout, binding) holds a camera block.
bool ConstantsRangeIsStereo(DeviceData* d, VkDescriptorSetLayout layout, uint32_t binding);
// The copy of a uniform block the right eye's set binds (Constants.cpp has the decision table); lock held.
enum class RightSource { Game, Sibling, ClaimSibling };
RightSource ConstantsRightSource(DeviceData* d, VkDescriptorSetLayout layout, uint32_t binding, VkBuffer buffer, VkBuffer* copy,
                                 VkDeviceSize range = VK_WHOLE_SIZE);
// Identity of a uniform range across every set sharing a layout.
inline uint64_t LearnKey(VkDescriptorSetLayout layout, uint32_t binding)
{
    return (uint64_t)layout * 0x9E3779B97F4A7C15ull ^ (uint64_t)binding;
}

// Constants path: a set seen while recording; consumerMask: the registers a matrix-positioned draw reads, so the submit
// patches only those (DX11's per-draw scoping). noClaimPipe: a draw that must stay unpatched (<=6 verts, EQUAL).
struct UsedSet { VkDescriptorSet set; uint32_t dynCount; uint32_t dyn[8]; uint64_t consumerMask; uint32_t fs = 0; VkPipeline pipeline = VK_NULL_HANDLE; VkPipeline noClaimPipe = VK_NULL_HANDLE; uint32_t noClaimW = 0, noClaimH = 0;
                 uint32_t noClaimBinding = UINT32_MAX;      // the skip-claim draw's position binding
                 uint32_t repointBinding = UINT32_MAX;      // the claimed position binding to re-point
                 uint32_t posBinding = UINT32_MAX; };       // claimedKeyRetry: the claimed position binding
void ConstantsInit(DeviceData* d);
void ConstantsDestroy(DeviceData* d);
// Before the real submit. `values`: what the submit's shader-path reads see (StereoParamsFlush's *written).
void ConstantsSubmit(DeviceData* d, VkQueue queue, uint32_t cbCount, const VkCommandBuffer* cbs, const StereoValues& values);
void ConstantsLogStats(DeviceData* d);
void ConstantsMapMemory(DeviceData* d, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size, void* ptr); // lock held
void ConstantsUnmapMemory(DeviceData* d, VkDeviceMemory mem);                                               // lock held
extern const HookEntry g_constantsHooks[];

void InstallNgxWatcherVK();                                          // NgxVK.cpp
bool ImageIsStereo(DeviceData* d, VkImage img, VkImage* sibling);    // lock held
bool OffAspect(uint32_t w, uint32_t h, const VkExtent2D& bb);        // aspect off the backbuffer's by over 0.03
void CommitMB(unsigned long long& used, unsigned long long& limit, unsigned long long& priv);   // Resources.cpp
VkDeviceMemory EnsureMirror(DeviceData* d, MemoryInfo& mi);          // lock held; same size and type as the game's

// Buffer twins (StereoBuffers.cpp). All return / take the lock as noted.
VkBuffer     BufferTwin(DeviceData* d, VkBuffer b);                  // lock held; null when none
VkBufferView BufferViewTwin(DeviceData* d, VkBufferView v);          // lock held; v itself when its buffer has no twin
void TwinOnCreateBuffer(DeviceData* d, VkBuffer buf);                // lock NOT held; sparse buffers
void TwinOnBindBuffer(DeviceData* d, VkBuffer buf);                  // lock NOT held; GPU-only buffers
void TwinOnDestroyBuffer(DeviceData* d, VkBuffer twin);              // lock NOT held
VkBuffer ScratchSlot(DeviceData* d, VkDeviceSize n, VkDeviceSize* off);   // lock NOT held
// KytyTiles.cpp, lock NOT held. TileRightBlock: pc's block pointer becomes a copy naming the right eye's lists;
// false: nothing to change.
void TilesLoadProfile();   // the <VKKyty> family's tile chain shaders and their list offsets
void TilesInit(DeviceData* d);
void TilesDestroy(DeviceData* d);
void TileNoteBuffer(DeviceData* d, VkBuffer buffer);
void TileForgetBuffer(DeviceData* d, VkBuffer buffer, VkDeviceSize size);
bool TileChainShader(DeviceData* d, uint32_t crc);
bool TileRightBlock(DeviceData* d, VkPipeline pipeline, uint32_t crc, uint32_t* pc, uint32_t dwords);
bool TileRightArgs(DeviceData* d, VkBuffer buf, VkDeviceSize off, VkBuffer* out, VkDeviceSize* outOff);
// <VKKyty><ChainWriter>: a compute dispatch's bound storage ranges (whole = offset 0, VK_WHOLE_SIZE); the right's copies
// swapped into the game's ranges around a right run, the left's restored after.
struct ChainBind { VkBuffer buffer; VkDeviceSize offset, size; bool written, whole; };
struct ChainSwap { VkBuffer buffer; VkDeviceSize off, size, copyOff; };
bool ChainOn(DeviceData* d);
bool ChainWriter(DeviceData* d, uint32_t crc);
void ChainSeed(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainBind>& binds);
bool ChainSwapIn(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainBind>& binds, VkBuffer args, VkDeviceSize argsOff, bool writer,
                 std::vector<ChainSwap>& swapped);
void ChainSwapOut(DeviceData* d, VkCommandBuffer cb, const std::vector<ChainSwap>& swapped, bool writer);
void ChainMirror(DeviceData* d, VkCommandBuffer cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize size, const void* data, uint32_t fill);
// bufferTrips through compute: ranges holding a doubled image's bytes have a right-eye copy until something else writes there.
uint32_t TripTexelBytes(VkFormat f);
bool TripKeep(DeviceData* d, VkBuffer buffer, VkDeviceSize off, VkDeviceSize size);
void TripForget(DeviceData* d, VkBuffer buffer, VkDeviceSize off, VkDeviceSize size);
uint64_t TripTwin(DeviceData* d, VkDescriptorBufferInfo& b);
// FrameGenVK.cpp: DLSS-G over two squeezed views. t_foreignCalls: inside a Streamline call recording into the
// game's command buffer.
extern thread_local int t_foreignCalls;
void FgInit(DeviceData* d);
void FgDestroy(DeviceData* d);
bool FgOn();
std::unique_lock<std::mutex> FgQueueLock();   // held around each queue call while DLSS-G runs
void FgSwapchainMade();
unsigned FgPresentsPerFrame();
bool FgNewFrame();   // at each present the layer sees: true once per frame the game drew (always without DLSS-G)
void FgRegion(uint32_t w, uint32_t h, VkRect2D* r);
bool FgInputImage(const VkImageCreateInfo& ci);
bool FgForeignCaller();
void TwinsDestroy(DeviceData* d);
extern const HookEntry g_twinHooks[];
bool ViewSibling(DeviceData* d, VkImageView view, VkImageView* sibling); // lock held
bool ViewOfDoubledImage(DeviceData* d, VkImageView view);              // lock held
bool RegisterSwapchainImages(DeviceData* d, VkSwapchainKHR sc);

// Command buffers the layer allocates itself take the loader's dispatch data here: a layer below this one finds its
// device through it, and without it fails on the first command.
inline void StampCommandBuffers(DeviceData* d, VkCommandBuffer* cbs, uint32_t count)
{
    for (uint32_t i = 0; d->setLoaderData && i < count; ++i) d->setLoaderData(d->device, cbs[i]);
}

// newFrame: FgNewFrame for this present (the depth assist steps once per frame the game drew).
void CompositePresent(DeviceData* d, VkQueue queue, VkPresentInfoKHR* info, std::vector<VkSemaphore>& outWait, bool newFrame);
void CompositeDestroy(DeviceData* d, SwapchainInfo& sc);

// Unified compute-shader composite for every output mode on the compute rail
// (Half-SBS, Full-SBS, TAB, Full-TAB, Checker, Anaglyph, RowIL, ColumnIL).
// SR Weave / Zondision / 3D Vision stay on their own rails; this one is for
// modes where wiz3D itself writes the final pixels. Lock held for all of these.
// Session 1: scaffold only. The dispatch returns false, so the current fragment-
// shader composite stays authoritative. Session 2 fills in the per-mode logic.
bool CompositeComputeDispatch(DeviceData* d, VkCommandBuffer cb, VkImage dst, VkImage left, VkImage right,
                              VkImageLayout dstLayout, uint32_t w, uint32_t h, uint32_t outputMode);
void CompositeComputeDestroyDevice(DeviceData* d);

// The DX9/DX11 on-screen display over the presented image (OSDRendererVK.cpp). Lock held for all of these.
void OsdTick(DeviceData* d);                // once per present
bool OsdWanted(DeviceData* d);              // an element is showing
// dst is w x h and in TRANSFER_DST_OPTIMAL before and after.
void OsdDraw(DeviceData* d, VkCommandBuffer cb, VkImage dst, VkFormat format, uint32_t w, uint32_t h);
// Compute OSD -- same contract as OsdDraw but works on queues without graphics (Wolf II compute-only present).
void OsdDrawCompute(DeviceData* d, VkCommandBuffer cb, VkImage dst, VkFormat format, uint32_t w, uint32_t h);
void OsdDestroySwapchain(DeviceData* d, SwapchainInfo& sc);
void OsdDestroyDevice(DeviceData* d);

// The DX9/DX11 stereo screenshot, Ctrl+F12 (ScreenshotVK.cpp). Lock held for all of these.
void ScreenshotTick();                      // once per present: takes the hotkey's request
bool ScreenshotArmed();                     // a request waits for a present to copy its eyes
// Both images are w x h and in TRANSFER_SRC_OPTIMAL; right null = one eye; squeezed = left holds both eyes already.
void ScreenshotCopy(DeviceData* d, VkCommandBuffer cb, VkImage left, VkImage right, VkFormat format, uint32_t w, uint32_t h, bool squeezed);
void ScreenshotWrite(DeviceData* d, VkQueue queue);   // after the submit holding the copies
void ScreenshotDestroy(DeviceData* d);

// 3D Vision Direct output through NV3D-Lib-vks3d's inverted-export flow
// (ThreeDVisionVK.cpp). Each frame copies left/right eyes into NV3DLib's
// shared SBS image, signals a timeline semaphore, and the lib's D3D9Ex +
// NvAPI side does the DXGI stereo present. Needs R418/R425-era drivers.
//
// Contract: ThreeDVisionFrame submits its own command buffer (sc.cmds[idx])
// with TRANSFER_SRC transitions on img/sib, CmdCopyImage of both eyes into
// the imported SBS halves, and a transition of img back to PRESENT_SRC_KHR
// so the caller's QueuePresent still accepts the swapchain image. On success
// it signals the swapchain's per-image binary semaphore (sc.done[idx]) and
// returns it via outDone for the caller to add to outWait. Also signals its
// own timeline semaphore and calls iface->Present(timelineValue) so the
// NV3DLib side flips the stereo pair on the monitor.
struct SwapchainInfo;
bool ThreeDVisionSelected();
bool ThreeDVisionFrame(DeviceData* d, SwapchainInfo& sc, VkQueue queue, uint32_t idx,
                       VkImage left, VkImage right, uint32_t w, uint32_t h,
                       VkSemaphore* outDone);
void ThreeDVisionShutdown(DeviceData* d);

// Scene depth (DepthSourceVK.cpp): the left eye's depth buffer of the scene pass, reduced on the GPU to a 64 x 36 grid
// at the end of that pass and read back a few frames later; on calibration frames also rows of both eyes' depth, from
// which a game with no detected projection gets its depth map (DepthCalibration.h). Lock NOT held for any of these.
struct DepthPassInfo
{
    VkImageView   view;            // the pass's depth attachment
    VkImageLayout layout;          // the depth aspect's layout after the pass
    VkImageLayout stencilLayout;   // the stencil aspect's (the same unless the pass says otherwise)
    bool          store;           // the attachment's contents survive the pass
    VkRect2D      area;            // render area
    float         minDepth, maxDepth;   // the viewport depth range most of its draws used
    float         vpX, vpWidth;    // ... and that viewport's left edge and width (the width the clip shift spans)
    bool          rangeKnown;      // false: no viewport was seen (a static one), 0..1 is assumed, the render area's width
    uint32_t      draws;
    // Why the command buffer rules the dispatch out (CommandBuffer.cpp DepthStateRefusal): its compute bindings or
    // push constants could not be put back exactly after it, or it would run under the game's conditional rendering.
    // Null when nothing does. The pass is still tallied, never reduced.
    const char*   stateRefusal;
};
struct DepthRecord { uint32_t slot, frame; bool submitted; };
enum DepthMapKind { DepthMapNone = 0, DepthMapRow = 1, DepthMapCalibrated = 2 };
// Whether the game's depth buffer may be used at all: stereo is on for the device and the profile's
// DepthAssistDepthBuffer allows it. The one decision both the sampled usage added at image creation and the reduction
// follow; off, the correlator is the depth assist's only source.
bool DepthSourceAllowed(const DeviceData* d);
// At the end of a stereo pass in a primary command buffer, after its replay: tallies it, and records the reduction
// into cb when it is the scene's pass (then true, and *out is what the submit hands back).
bool DepthSourcePassEnd(DeviceData* d, VkCommandBuffer cb, const DepthPassInfo& p, DepthRecord* out);
// After a successful submit on `queue` of command buffers holding these records: fences their completion. `values`:
// what the submit drew with (StereoParamsFlush's *written).
void DepthSourceSubmitted(DeviceData* d, VkQueue queue, const std::vector<DepthRecord>& recs, const StereoValues& values);
void DepthSourcePresent(DeviceData* d);                  // once per frame presented (FgNewFrame): picks next frame's pass, collects readbacks
struct DepthGridSample
{
    uint64_t     seq = 0;          // 1, 2, ... per readback
    float        cells[64 * 36];   // invW, row 0 at the top; 0 sky or nothing nearer
    float        skyInvW = 0.f;
    float        mapA = 0.f, mapB = 0.f;          // the map the cells were made with, invW = a + b * stored, composed with
    float        minDepth = 0.f, maxDepth = 1.f;  // this viewport depth range
    int          mapKind = 0;      // DepthMapRow (the constants path's projection) or DepthMapCalibrated (measured)
    StereoValues values;           // what the measured frame was drawn with
    uint32_t     frame = 0;        // the present count it was recorded in
};
bool DepthSourceLatest(DeviceData* d, uint64_t afterSeq, DepthGridSample* out);   // a readback newer than afterSeq
void DepthSourceForgetImage(DeviceData* d, VkImage image);
void DepthSourceDestroy(DeviceData* d);
// CommandBuffer.cpp, lock NOT held, both before the driver's submit returns: the depth records of these command
// buffers, marked submitted (as they were before the marking, in `out`); and, when that submit failed, the marking
// undone for the same command buffers in the same order.
void CmdStateTakeDepthRecords(DeviceData* d, uint32_t count, const VkCommandBuffer* cbs, std::vector<DepthRecord>& out);
void CmdStateReturnDepthRecords(DeviceData* d, uint32_t count, const VkCommandBuffer* cbs, const std::vector<DepthRecord>& taken);

// The image correlator and the depth-assist loops (AutoFocusVK.cpp), one state per swapchain (keyed by its
// SwapchainInfo). The correlator runs while a depth assist or the laser sight is on and the depth source has not
// produced a sample recently: a per-eye ROI copy in the composite cb, a worker thread (the ShiftFinder base in
// S3DAPI/ImageProcessing) that finds the disparity at the screen centre. DepthAssistPresent runs once per frame the
// game drew (FgNewFrame: not again for DLSS-G's generated frames) on every present path: it takes the newest sample
// (depth grid, else correlator), runs auto-convergence or autofocus and the aim depth, and publishes the convergence;
// nothing is written into the preset.
void AutoFocusRecordCopy(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage leftImg, VkImage rightImg, uint32_t imageIdx);
void AutoFocusKick(DeviceData* d, SwapchainInfo& sc, uint32_t imageIdx);
void DepthAssistPresent(DeviceData* d, SwapchainInfo& sc);
float AimDepthFor(DeviceData* d, SwapchainInfo& sc);     // the smoothed aim invW, or 1 / convergence before a sample
void AutoFocusDestroySwapchain(SwapchainInfo& sc);
void AutoFocusDestroyAll();

// The laser sight (LaserSightVK.cpp), Ctrl+Num /: a crosshair drawn into each eye's image before composition, at the
// disparity the world has at the aim depth, so every output mode carries it at that depth. Both images (right may be
// null) are in `layout` before and after; they need TRANSFER_DST usage. scaleX/scaleY: how many eye pixels one output
// pixel spans, so the sight keeps its size on screen. Lock held.
void LaserSightDrawEyes(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage left, VkImage right,
                        VkImageLayout layout, uint32_t scaleX, uint32_t scaleY);
// Frame generation, where no eye image is left to draw into: the sight over an image holding both eyes, after DLSS-G,
// so real and generated frames alike carry it sharp and nothing interpolates it (LaserSightPlacement.h). `squeezed`:
// the presented image, each eye squeezed into half of `region` (FrameGenVK.cpp Compose); else the weave's input, the
// two halves stretched back to `region` and `region` one swapchain width further on. `layout` before and after; the
// image needs TRANSFER_DST usage. Output pixels are the image's own (no scale). Lock held.
void LaserSightDrawPair(DeviceData* d, SwapchainInfo& sc, VkCommandBuffer cb, VkImage image, VkImageLayout layout,
                        const VkRect2D& region, bool squeezed);
uint32_t LaserSightScaleX(uint32_t outputMode);
uint32_t LaserSightScaleY(uint32_t outputMode);
void LaserSightDestroy(DeviceData* d);

// 0.4.5: release the per-eye motion-vector twin scratch for DLSS-SR
// (NgxVK.cpp). Called from Hook_DestroyDevice.
void NgxMvTwinDestroy(DeviceData* d);

// Katanga output through a VK->D3D11 KMT-shared SBS texture (KatangaVK.cpp).
// Each frame: wait Katanga's setup mutex, copy both eyes into the shared SBS
// halves, WAIT the submit fence (pure-mutex protocol has no better sync),
// release the mutex. On shutdown, null the mapped view then release the
// texture.
bool KatangaSelected();
bool KatangaFrame(DeviceData* d, SwapchainInfo& sc, VkQueue queue, uint32_t idx,
                  VkImage left, VkImage right, uint32_t w, uint32_t h,
                  VkSemaphore* outDone);
void KatangaShutdown(DeviceData* d);

// SR weave through a private D3D11 device and shared textures (Weave.cpp).
// Lock held for all of these.
bool WeaveSelected();
bool WeaveFrame(DeviceData* d, SwapchainInfo& sc, VkQueue queue, uint32_t idx, VkImage img, VkImage sib,
                const VkPresentInfoKHR* info, bool firstSwapchain, bool graphics, VkSemaphore* outDone);
void WeaveFreeCommands(DeviceData* d, SwapchainInfo& sc);   // before the swapchain's command pool changes
void WeaveDestroySwapchain(DeviceData* d, SwapchainInfo& sc);
void WeaveDestroyDevice(DeviceData* d);

void CmdStateFree(DeviceData* d, VkCommandBuffer cb);                // lock held
void Log(const char* fmt, ...);
void Breadcrumb(const char* fmt, ...);   // last layer action, printed by the fault handler
void LogFrameStats(DeviceData* d);

}} // namespace wiz3d::vk

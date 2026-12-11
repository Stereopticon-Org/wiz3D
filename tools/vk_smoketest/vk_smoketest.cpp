// Minimal Vulkan smoke-test harness for the wiz3D Vulkan layer.
//
// Goal: drive enough of the vkCreateInstance / vkCreateDevice / swapchain /
// Present path to exercise the layer's one-time init and per-frame hooks,
// then exit cleanly. The clear-colour loop is intentionally dumb -- what
// we're testing is whether:
//
//   - the layer loads under VK_LAYER_wiz3D_stereo
//   - CreateDevice adds VK_EXT_memory_budget when available (issue #56)
//   - CreateSwapchainKHR adds the layer's SwapchainInfo + spins up OSD /
//     compute composite pipelines
//   - a few Present calls run OSD, the image correlator (the presets'
//     DepthAssist defaults to auto-convergence), mirror sibling images, etc.
//
// We don't verify pixel content; we rely on the layer's own log. After
// the run the user greps wiz3D_Logs\\S3DWrapperVK.log for the usual
// one-time setup lines.
//
// Build: tools/vk_smoketest/vk_smoketest.vcxproj. Depends on
// vulkan-1.lib (SDK). No GLFW; uses plain Win32.

#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const wchar_t* kWindowClass = L"wiz3D_vk_smoketest";
static const wchar_t* kWindowTitle = L"wiz3D Vulkan smoke test";

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    switch (msg)
    {
    case WM_DESTROY: PostQuitMessage(0); return 0;
    case WM_KEYDOWN: if (wParam == VK_ESCAPE) PostQuitMessage(0); return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

static void die(const char* fmt, ...)
{
    char buf[512];
    va_list ap; va_start(ap, fmt); _vsnprintf_s(buf, sizeof(buf), _TRUNCATE, fmt, ap); va_end(ap);
    fprintf(stderr, "FATAL: %s\n", buf);
    fflush(stderr);
    ExitProcess(1);
}

static void info(const char* fmt, ...)
{
    char buf[512];
    va_list ap; va_start(ap, fmt); _vsnprintf_s(buf, sizeof(buf), _TRUNCATE, fmt, ap); va_end(ap);
    printf("[smoketest] %s\n", buf);
    fflush(stdout);
}

int main(int argc, char** argv)
{
    // Frame count override: `vk_smoketest 60` runs 60 frames then exits.
    int frameCount = 30;
    if (argc >= 2) frameCount = atoi(argv[1]);
    if (frameCount < 1) frameCount = 30;
    info("wiz3D Vulkan smoke test: %d frames, then exit cleanly.", frameCount);

    // 1. Win32 window (minimal, offscreen-sized).
    WNDCLASSEXW wc = { sizeof(wc) };
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.lpszClassName = kWindowClass;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (!RegisterClassExW(&wc)) die("RegisterClassExW");

    HWND hwnd = CreateWindowExW(0, kWindowClass, kWindowTitle, WS_OVERLAPPEDWINDOW,
                                CW_USEDEFAULT, CW_USEDEFAULT, 800, 600,
                                nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) die("CreateWindow");
    ShowWindow(hwnd, SW_SHOW);

    // 2. VkInstance with the wiz3D layer.
    const char* layers[] = { "VK_LAYER_wiz3D_stereo" };
    const char* instExts[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME };

    VkApplicationInfo appInfo = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.pApplicationName = "wiz3D_vk_smoketest";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &appInfo;
    ici.enabledLayerCount = 1;
    ici.ppEnabledLayerNames = layers;
    ici.enabledExtensionCount = (uint32_t)(sizeof(instExts) / sizeof(instExts[0]));
    ici.ppEnabledExtensionNames = instExts;

    VkInstance inst;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    if (r != VK_SUCCESS) die("vkCreateInstance failed: %d (is VK_LAYER_PATH set to the folder with VK_LAYER_wiz3D_stereo.json?)", r);
    info("vkCreateInstance OK (wiz3D layer loaded).");

    // 3. Pick first physical device.
    uint32_t pdCount = 0;
    vkEnumeratePhysicalDevices(inst, &pdCount, nullptr);
    if (!pdCount) die("no physical devices");
    std::vector<VkPhysicalDevice> pds(pdCount);
    vkEnumeratePhysicalDevices(inst, &pdCount, pds.data());
    VkPhysicalDevice pd = pds[0];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    info("GPU: %s", props.deviceName);

    // 4. Surface.
    VkWin32SurfaceCreateInfoKHR sci = { VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
    sci.hinstance = wc.hInstance;
    sci.hwnd = hwnd;
    VkSurfaceKHR surface;
    if (vkCreateWin32SurfaceKHR(inst, &sci, nullptr, &surface) != VK_SUCCESS) die("CreateWin32Surface");

    // 5. Queue family that supports present + graphics.
    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i)
    {
        VkBool32 pres = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &pres);
        if (pres && (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qfi = i; break; }
    }
    if (qfi == UINT32_MAX) die("no graphics + present queue family");

    // 6. Device.
    float priority = 1.0f;
    VkDeviceQueueCreateInfo dqci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    dqci.queueFamilyIndex = qfi;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &priority;

    const char* devExts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = devExts;

    VkDevice dev;
    if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) die("CreateDevice");
    info("vkCreateDevice OK.");

    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);

    // 7. Swapchain.
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps);
    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmtCount, fmts.data());

    VkSwapchainCreateInfoKHR scci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
    scci.surface = surface;
    scci.minImageCount = caps.minImageCount < 3 ? 3 : caps.minImageCount;
    scci.imageFormat = fmts[0].format;
    scci.imageColorSpace = fmts[0].colorSpace;
    scci.imageExtent = caps.currentExtent;
    scci.imageArrayLayers = 1;
    scci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    scci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    scci.preTransform = caps.currentTransform;
    scci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    scci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    scci.clipped = VK_TRUE;

    VkSwapchainKHR sc;
    if (vkCreateSwapchainKHR(dev, &scci, nullptr, &sc) != VK_SUCCESS) die("CreateSwapchain");
    info("vkCreateSwapchainKHR OK: %ux%u fmt=%d", scci.imageExtent.width, scci.imageExtent.height, (int)scci.imageFormat);

    uint32_t imgCount = 0;
    vkGetSwapchainImagesKHR(dev, sc, &imgCount, nullptr);
    std::vector<VkImage> images(imgCount);
    vkGetSwapchainImagesKHR(dev, sc, &imgCount, images.data());

    // 8. Command pool + a cb per image.
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpci.queueFamilyIndex = qfi;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    vkCreateCommandPool(dev, &cpci, nullptr, &pool);

    std::vector<VkCommandBuffer> cbs(imgCount);
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = imgCount;
    vkAllocateCommandBuffers(dev, &cbai, cbs.data());

    // 9. Sync primitives.
    std::vector<VkSemaphore> acquireSems(imgCount), presentSems(imgCount);
    std::vector<VkFence> fences(imgCount);
    for (uint32_t i = 0; i < imgCount; ++i)
    {
        VkSemaphoreCreateInfo ssi = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        vkCreateSemaphore(dev, &ssi, nullptr, &acquireSems[i]);
        vkCreateSemaphore(dev, &ssi, nullptr, &presentSems[i]);
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(dev, &fci, nullptr, &fences[i]);
    }

    info("Entering present loop (%d frames).", frameCount);
    for (int frame = 0; frame < frameCount; ++frame)
    {
        // Pump messages.
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) { frame = frameCount; break; }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (frame >= frameCount) break;

        uint32_t sem = frame % imgCount;
        vkWaitForFences(dev, 1, &fences[sem], VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fences[sem]);

        uint32_t imgIdx;
        VkResult ar = vkAcquireNextImageKHR(dev, sc, UINT64_MAX, acquireSems[sem], VK_NULL_HANDLE, &imgIdx);
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) { info("AcquireNextImage returned %d, stopping.", ar); break; }

        VkCommandBuffer cb = cbs[imgIdx];
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);

        // UNDEFINED -> TRANSFER_DST, clear, -> PRESENT_SRC_KHR.
        VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = images[imgIdx];
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

        // Animated clear so the window does something visible even without stereo.
        VkClearColorValue clear = {};
        const float t = (float)frame / (float)frameCount;
        clear.float32[0] = 0.2f + 0.3f * t;
        clear.float32[1] = 0.3f;
        clear.float32[2] = 0.5f - 0.2f * t;
        clear.float32[3] = 1.0f;
        VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cb, images[imgIdx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);

        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

        vkEndCommandBuffer(cb);

        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &acquireSems[sem];
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &presentSems[sem];
        vkQueueSubmit(queue, 1, &si, fences[sem]);

        VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &presentSems[sem];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &imgIdx;
        vkQueuePresentKHR(queue, &pi);

        if (frame == 0 || frame == frameCount - 1 || (frame % 10) == 0)
            info("frame %d / %d", frame + 1, frameCount);
    }

    vkDeviceWaitIdle(dev);

    // Teardown.
    for (uint32_t i = 0; i < imgCount; ++i)
    {
        vkDestroyFence(dev, fences[i], nullptr);
        vkDestroySemaphore(dev, acquireSems[i], nullptr);
        vkDestroySemaphore(dev, presentSems[i], nullptr);
    }
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroySwapchainKHR(dev, sc, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroySurfaceKHR(inst, surface, nullptr);
    vkDestroyInstance(inst, nullptr);
    DestroyWindow(hwnd);

    info("Smoke test completed cleanly. Check wiz3D_Logs\\S3DWrapperVK.log for the layer's one-time setup lines.");
    return 0;
}

/*
 * Project : wiz3D Stereo Driver
 * 0.5.1 Vulkan implicit layer auto-registration
 */

#pragma once

#include "S3DAPI.h"

// ------------------------------------------------------------------
// Vulkan implicit layer auto-registration.
//
// When the user turns on <EnableAutoImplicitLayer Value="1"/> in
// wiz3D_Config.xml, the Vulkan wrapper calls EnsureVulkanImplicitLayerRegistered()
// the first time a profile-matched game loads it. That writes one HKCU
// value naming the layer JSON that sits next to the currently-loaded
// S3DAPI.dll. From then on, every Vulkan app the user runs sees that
// value and chains the layer in automatically, without a vulkan-1.dll
// proxy in the game folder or a launch script setting VK_ADD_LAYER_PATH
// and VK_LOADER_LAYERS_ENABLE by hand.
//
// Registration target:
//   HKEY_CURRENT_USER\Software\Khronos\Vulkan\ImplicitLayers
//     <full path to VK_LAYER_wiz3D_stereo.json>   REG_DWORD   0  (enabled)
//
// HKCU (user-scope) means no admin elevation and the entry only affects
// this Windows user's Vulkan apps. One wiz3D installation is treated as
// live per user: if a different wiz3D install already registered its
// JSON path, the stale value is cleared before the new one is written.
//
// Safety: the caller is expected to call Ensure() ONLY after confirming
// the current process matched a wiz3D profile, so the layer never
// registers itself from inside an unrelated Vulkan app it happens to
// have been loaded into. The layer's passthrough-for-unknown-exe
// branch in vkCreateInstance is the complementary safety net.
//
// Idempotent: calling Ensure() when the exact same JSON path is already
// registered is a no-op and returns true.
// ------------------------------------------------------------------

// Registers wiz3D's Vulkan layer manifest (the VK_LAYER_wiz3D_stereo.json
// next to the currently-loaded S3DAPI.dll) as a per-user Vulkan implicit
// layer. Returns true on success or if already registered, false on any
// error (registry access denied, cannot resolve the JSON path, etc).
bool S3DAPI_API EnsureVulkanImplicitLayerRegistered();

// Removes the HKCU implicit-layer entry for the JSON next to the
// currently-loaded S3DAPI.dll. Returns true if removed or already absent,
// false on registry error.
bool S3DAPI_API UnregisterVulkanImplicitLayer();

// Returns true if the HKCU implicit-layer value naming THIS wiz3D
// installation's JSON path already exists.
bool S3DAPI_API IsVulkanImplicitLayerRegistered();

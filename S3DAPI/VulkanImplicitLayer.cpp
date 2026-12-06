/*
 * Project : wiz3D Stereo Driver
 * 0.5.1 Vulkan implicit layer auto-registration
 */

#include "stdafx.h"
#include "VulkanImplicitLayer.h"

#include <windows.h>
#include <shlwapi.h>
#include <string>

#pragma comment(lib, "shlwapi.lib")

namespace {

// Resolves the directory containing the currently-loaded S3DAPI.dll by
// asking Windows for the module that owns this very function pointer.
// Called from any wrapper (VK layer, DX9, DX10/11, HD3D, OGL, NDM) --
// returns the absolute path to VK_LAYER_wiz3D_stereo.json if we can find
// it, by searching a short list of relative locations:
//
//   1. Next to S3DAPI.dll itself (how the Vulkan release ships).
//   2. ../../Vulkan/64-bit/ relative to S3DAPI.dll (how the full
//      release zip's Stereo-Injector tree lays out the sibling folders
//      -- e.g., called from Stereo-Injector/DX9/64-bit/S3DAPI.dll with
//      the VK files at Stereo-Injector/Vulkan/64-bit/).
//   3. ../Vulkan/64-bit/ (for HD3D/<arch>/ sibling layouts).
//
// Returns true and fills `out` with the first path that exists on disk.
// Returns false if none of them do -- the caller then skips registration
// quietly.
bool GetLayerJsonPath(wchar_t out[MAX_PATH])
{
	HMODULE self = nullptr;
	if (!GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
			GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&GetLayerJsonPath),
			&self) || !self)
		return false;

	wchar_t dllPath[MAX_PATH];
	DWORD n = GetModuleFileNameW(self, dllPath, MAX_PATH);
	if (n == 0 || n >= MAX_PATH) return false;
	if (!PathRemoveFileSpecW(dllPath)) return false;

	static const wchar_t* const kCandidates[] = {
		L"VK_LAYER_wiz3D_stereo.json",
		L"..\\..\\Vulkan\\64-bit\\VK_LAYER_wiz3D_stereo.json",
		L"..\\Vulkan\\64-bit\\VK_LAYER_wiz3D_stereo.json",
	};
	for (const wchar_t* rel : kCandidates)
	{
		wchar_t candidate[MAX_PATH];
		if (!PathCombineW(candidate, dllPath, rel)) continue;
		// Canonicalise, then PathFileExists.
		wchar_t canon[MAX_PATH];
		if (!PathCanonicalizeW(canon, candidate)) continue;
		if (PathFileExistsW(canon))
		{
			wcscpy_s(out, MAX_PATH, canon);
			return true;
		}
	}
	return false;
}

constexpr const wchar_t* kImplicitLayersKey =
	L"Software\\Khronos\\Vulkan\\ImplicitLayers";

// Reads every value name under HKCU implicit-layers and looks for a
// name whose base filename matches ours (VK_LAYER_wiz3D_stereo.json).
// Writes any match's full path into `found` and returns true. This lets
// us clean up stale entries left behind by an earlier wiz3D install
// under a different folder before we register the new location.
bool FindStaleWiz3DEntry(HKEY hKey, const wchar_t* excludePath, std::wstring& found)
{
	found.clear();
	DWORD index = 0;
	wchar_t valueName[MAX_PATH];
	for (;;)
	{
		DWORD nameLen = MAX_PATH;
		DWORD type = 0;
		LONG rc = RegEnumValueW(hKey, index, valueName, &nameLen,
			nullptr, &type, nullptr, nullptr);
		if (rc == ERROR_NO_MORE_ITEMS) break;
		if (rc != ERROR_SUCCESS) return false;
		++index;

		if (type != REG_DWORD) continue;
		// Case-insensitive match on the base filename only. One wiz3D
		// install is live per user; a DIFFERENT path with the same
		// JSON name is stale.
		const wchar_t* leaf = PathFindFileNameW(valueName);
		if (_wcsicmp(leaf, L"VK_LAYER_wiz3D_stereo.json") != 0) continue;
		if (excludePath && _wcsicmp(valueName, excludePath) == 0) continue;
		found.assign(valueName);
		return true;
	}
	return false;
}

} // anonymous namespace

bool EnsureVulkanImplicitLayerRegistered()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
		return false;

	// Open-or-create the implicit-layers subkey under HKCU. Create
	// rather than fail-if-absent because the path only exists if
	// something registered an implicit layer before.
	HKEY hKey = nullptr;
	LONG rc = RegCreateKeyExW(HKEY_CURRENT_USER, kImplicitLayersKey,
		0, nullptr, 0, KEY_READ | KEY_WRITE | KEY_QUERY_VALUE,
		nullptr, &hKey, nullptr);
	if (rc != ERROR_SUCCESS || !hKey)
		return false;

	bool ok = false;
	do
	{
		// Idempotent fast path: if the exact value already exists
		// with the enabled DWORD, we're done.
		DWORD existing = 0, existingSize = sizeof(existing), existingType = 0;
		rc = RegQueryValueExW(hKey, jsonPath, nullptr, &existingType,
			reinterpret_cast<BYTE*>(&existing), &existingSize);
		if (rc == ERROR_SUCCESS && existingType == REG_DWORD && existing == 0)
		{
			ok = true;
			// Still scan for stale siblings from earlier installs.
		}

		// Drop a stale wiz3D-named entry at a different path, if any.
		// The loader tries every implicit-layers value in enumeration
		// order; leaving an older one around means it loads the stale
		// DLL first and ours never runs.
		std::wstring stale;
		if (FindStaleWiz3DEntry(hKey, jsonPath, stale))
		{
			RegDeleteValueW(hKey, stale.c_str());
			// Carry on — deletion failure is not fatal.
		}

		// Write our value (enabled = REG_DWORD 0).
		const DWORD zero = 0;
		rc = RegSetValueExW(hKey, jsonPath, 0, REG_DWORD,
			reinterpret_cast<const BYTE*>(&zero), sizeof(zero));
		if (rc == ERROR_SUCCESS)
			ok = true;
	}
	while (false);

	RegCloseKey(hKey);
	return ok;
}

bool UnregisterVulkanImplicitLayer()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
		return false;

	HKEY hKey = nullptr;
	LONG rc = RegOpenKeyExW(HKEY_CURRENT_USER, kImplicitLayersKey,
		0, KEY_SET_VALUE, &hKey);
	if (rc == ERROR_FILE_NOT_FOUND)
		return true;        // nothing to remove
	if (rc != ERROR_SUCCESS || !hKey)
		return false;

	rc = RegDeleteValueW(hKey, jsonPath);
	RegCloseKey(hKey);
	return (rc == ERROR_SUCCESS || rc == ERROR_FILE_NOT_FOUND);
}

bool IsVulkanImplicitLayerRegistered()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
		return false;

	HKEY hKey = nullptr;
	LONG rc = RegOpenKeyExW(HKEY_CURRENT_USER, kImplicitLayersKey,
		0, KEY_QUERY_VALUE, &hKey);
	if (rc != ERROR_SUCCESS || !hKey)
		return false;

	DWORD existing = 0, existingSize = sizeof(existing), existingType = 0;
	rc = RegQueryValueExW(hKey, jsonPath, nullptr, &existingType,
		reinterpret_cast<BYTE*>(&existing), &existingSize);
	RegCloseKey(hKey);
	return (rc == ERROR_SUCCESS && existingType == REG_DWORD && existing == 0);
}

/*
 * Project : wiz3D Stereo Driver
 * 0.5.1 Vulkan implicit layer auto-registration
 *
 * Decides where (or whether) to register the wiz3D Vulkan layer so the
 * loader picks it up for the running game. Three paths:
 *
 *   1. Game dir already has a vulkan-1.dll proxy next to the EXE: the
 *      proxy chains our layer directly, no registry write needed. Skip.
 *   2. Game process is elevated (admin token, or UAC off with admin
 *      account): the Vulkan loader ignores HKCU implicit layers in that
 *      case, so an HKCU write would be a dead letter. Since we already
 *      have the admin token we need, register in HKLM instead so the
 *      elevated loader actually reads it.
 *   3. Otherwise: register in HKCU (per-user, no admin needed).
 *
 * The wiki Troubleshooting + API-Vulkan.md call out the elevation gotcha
 * so users on a non-admin-fixable setup (locked-down machines, Steam
 * stuck on Run-as-admin) can either install the proxy or flip UAC back
 * on. The HKLM path is a convenience for users whose elevation is
 * intentional (UAC off by design).
 *
 * Logging: every decision writes to OutputDebugString with a [wiz3D]
 * prefix so a user with DebugView can diagnose "Vulkan game shows no
 * stereo" in one glance.
 */

#include "stdafx.h"
#include "VulkanImplicitLayer.h"

#include <windows.h>
#include <shlwapi.h>
#include <string>

#pragma comment(lib, "shlwapi.lib")

namespace {

void Log(const char* fmt, ...)
{
	char buf[512];
	va_list args;
	va_start(args, fmt);
	vsnprintf(buf, sizeof(buf), fmt, args);
	va_end(args);
	OutputDebugStringA(buf);
}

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

// The Vulkan loader's elevation check. Matches what the loader itself
// does: GetTokenInformation(TokenElevation) on the process token. A
// process is elevated when its token carries the admin SID in enabled
// state -- that's true when the user elevated via UAC consent, when
// the EXE has the Run-as-admin flag, when Steam.exe itself is elevated
// (child processes inherit), and when UAC is off with an admin account
// (every process effectively runs with an elevated token in that case).
bool IsProcessElevated()
{
	HANDLE token = nullptr;
	if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token) || !token)
		return false;

	TOKEN_ELEVATION elev = {};
	DWORD cb = 0;
	BOOL ok = GetTokenInformation(token, TokenElevation, &elev, sizeof(elev), &cb);
	CloseHandle(token);
	return ok && elev.TokenIsElevated != 0;
}

// Returns true if there's a vulkan-1.dll next to the main EXE. That's
// how our (and other) Vulkan proxies self-install: one DLL next to the
// game that the game's static import resolves to, and which chains our
// layer directly. If one's already there, the layer is already being
// loaded through it -- a registry write would be redundant and noisy.
bool GameDirHasVulkanProxy()
{
	wchar_t exePath[MAX_PATH];
	DWORD n = GetModuleFileNameW(nullptr, exePath, MAX_PATH);
	if (n == 0 || n >= MAX_PATH) return false;
	if (!PathRemoveFileSpecW(exePath)) return false;

	wchar_t vulkanPath[MAX_PATH];
	if (!PathCombineW(vulkanPath, exePath, L"vulkan-1.dll")) return false;
	return PathFileExistsW(vulkanPath) != FALSE;
}

enum class LayerScope { None, HKCU, HKLM };

// Pick the right scope for the running process. Matches the loader's
// view of what it will actually read; never queries the registry.
LayerScope DecideScope()
{
	if (GameDirHasVulkanProxy())
	{
		Log("[wiz3D] Vulkan implicit layer: vulkan-1.dll proxy already next to "
		    "game EXE; no registry write needed.\n");
		return LayerScope::None;
	}
	if (IsProcessElevated())
	{
		Log("[wiz3D] Vulkan implicit layer: process is elevated. HKCU implicit "
		    "layers are ignored by the Vulkan loader in elevated processes; "
		    "registering in HKLM instead so the layer actually loads.\n");
		Log("[wiz3D]   If this surprises you: Windows UAC is likely off and your "
		    "account is admin, so every process runs elevated. See "
		    "wiki/API-Vulkan.md Install path for the fuller explanation.\n");
		return LayerScope::HKLM;
	}
	Log("[wiz3D] Vulkan implicit layer: registering in HKCU (non-elevated, "
	    "per-user, no admin needed).\n");
	return LayerScope::HKCU;
}

const char* ScopeName(LayerScope s)
{
	return s == LayerScope::HKLM ? "HKLM"
	     : s == LayerScope::HKCU ? "HKCU"
	     : "None";
}

HKEY RootForScope(LayerScope s)
{
	return s == LayerScope::HKLM ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER;
}

// Reads every value name under implicit-layers and looks for a name
// whose base filename matches ours (VK_LAYER_wiz3D_stereo.json). Writes
// any match's full path into `found` and returns true. This lets us
// clean up stale entries left behind by an earlier wiz3D install under
// a different folder before we register the new location.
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

bool RegisterAtScope(LayerScope scope, const wchar_t* jsonPath)
{
	if (scope == LayerScope::None) return true;

	HKEY hKey = nullptr;
	LONG rc = RegCreateKeyExW(RootForScope(scope), kImplicitLayersKey,
		0, nullptr, 0, KEY_READ | KEY_WRITE | KEY_QUERY_VALUE,
		nullptr, &hKey, nullptr);
	if (rc != ERROR_SUCCESS || !hKey)
	{
		Log("[wiz3D] Vulkan implicit layer: %s open/create failed (%ld). "
		    "Registration not applied.\n", ScopeName(scope), rc);
		return false;
	}

	bool ok = false;

	// Idempotent fast path: if the exact value already exists with the
	// enabled DWORD, we're done.
	DWORD existing = 0, existingSize = sizeof(existing), existingType = 0;
	rc = RegQueryValueExW(hKey, jsonPath, nullptr, &existingType,
		reinterpret_cast<BYTE*>(&existing), &existingSize);
	if (rc == ERROR_SUCCESS && existingType == REG_DWORD && existing == 0)
		ok = true;

	// Drop a stale wiz3D-named entry at a different path, if any. The
	// loader tries every implicit-layers value in enumeration order;
	// leaving an older one around means it loads the stale DLL first
	// and ours never runs.
	std::wstring stale;
	if (FindStaleWiz3DEntry(hKey, jsonPath, stale))
	{
		RegDeleteValueW(hKey, stale.c_str());
		// Carry on - deletion failure is not fatal.
	}

	// Write our value (enabled = REG_DWORD 0).
	const DWORD zero = 0;
	rc = RegSetValueExW(hKey, jsonPath, 0, REG_DWORD,
		reinterpret_cast<const BYTE*>(&zero), sizeof(zero));
	if (rc == ERROR_SUCCESS)
	{
		ok = true;
	}
	else
	{
		Log("[wiz3D] Vulkan implicit layer: %s set-value failed (%ld). This "
		    "can happen on locked-down machines even for admins.\n",
		    ScopeName(scope), rc);
	}

	RegCloseKey(hKey);
	return ok;
}

bool UnregisterAtScope(LayerScope scope, const wchar_t* jsonPath)
{
	if (scope == LayerScope::None) return true;

	HKEY hKey = nullptr;
	LONG rc = RegOpenKeyExW(RootForScope(scope), kImplicitLayersKey,
		0, KEY_SET_VALUE, &hKey);
	if (rc == ERROR_FILE_NOT_FOUND) return true;  // nothing to remove
	if (rc != ERROR_SUCCESS || !hKey) return false;

	rc = RegDeleteValueW(hKey, jsonPath);
	RegCloseKey(hKey);
	return (rc == ERROR_SUCCESS || rc == ERROR_FILE_NOT_FOUND);
}

bool IsRegisteredAtScope(LayerScope scope, const wchar_t* jsonPath)
{
	if (scope == LayerScope::None) return false;

	HKEY hKey = nullptr;
	LONG rc = RegOpenKeyExW(RootForScope(scope), kImplicitLayersKey,
		0, KEY_QUERY_VALUE, &hKey);
	if (rc != ERROR_SUCCESS || !hKey) return false;

	DWORD existing = 0, existingSize = sizeof(existing), existingType = 0;
	rc = RegQueryValueExW(hKey, jsonPath, nullptr, &existingType,
		reinterpret_cast<BYTE*>(&existing), &existingSize);
	RegCloseKey(hKey);
	return (rc == ERROR_SUCCESS && existingType == REG_DWORD && existing == 0);
}

} // anonymous namespace

bool EnsureVulkanImplicitLayerRegistered()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
	{
		Log("[wiz3D] Vulkan implicit layer: layer JSON not found next to any "
		    "known wrapper layout; skipping registration.\n");
		return false;
	}

	LayerScope scope = DecideScope();
	return RegisterAtScope(scope, jsonPath);
}

bool UnregisterVulkanImplicitLayer()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
		return false;

	// Clear from both scopes so uninstalls are complete regardless of
	// which scope the last registration used.
	bool okHkcu = UnregisterAtScope(LayerScope::HKCU, jsonPath);
	bool okHklm = UnregisterAtScope(LayerScope::HKLM, jsonPath);
	return okHkcu && okHklm;
}

bool IsVulkanImplicitLayerRegistered()
{
	wchar_t jsonPath[MAX_PATH];
	if (!GetLayerJsonPath(jsonPath))
		return false;

	// Report true if either scope has us -- the loader reads from
	// whichever one is appropriate for the current process.
	return IsRegisteredAtScope(LayerScope::HKCU, jsonPath)
	    || IsRegisteredAtScope(LayerScope::HKLM, jsonPath);
}

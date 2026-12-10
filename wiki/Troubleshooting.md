# Troubleshooting

Common problems, in rough order of how often they come up.

## Game crashes immediately on launch

1. **Wrong architecture.** DX10-11 games may be 32-bit even in 2020s titles. Right-click game exe → Properties → Details → look at "Platform" (or try Task Manager → Details). Switch between `DX10-11/32-bit/` and `DX10-11/64-bit/`.
2. **Wrong API folder.** If the game is DX9 and you copied DX10-11 DLLs, the wrong `d3d9.dll` isn't being proxied so the game sees nothing special — but a `d3d11.dll`+`dxgi.dll` next to a DX9 exe can still confuse some anti-cheat / crash handlers.
3. **Antivirus / EAC / BattlEye.** wiz3D is a proxy DLL. Any kernel-level anti-cheat will reject it. There's no workaround — those games are off-limits.
4. **Missing OutputMethods subfolder.** The output compositors live in `OutputMethods/` next to the main wrappers. Must be copied as a sibling folder, not flattened.
5. **DLLs from different wiz3D builds.** `S3DAPI.dll` and the other wiz3D DLLs next to it must come from the same release. Copy the whole folder again rather than one file.

## Numpad 4 seems to work but Ctrl+F5 wipes my settings

This is almost always a **write-permission problem**, not a wiz3D bug.

**Diagnosis**: run the game as Administrator once. Tune to your taste. Press Numpad 4. Exit. Open the game's folder in Explorer — is `UserProfile.xml` present with recent timestamp? If no, the write was silently dropped before.

**Cause**: `C:\Program Files*` is write-locked for non-elevated processes. Numpad 4 attempts a save, Windows discards it, the in-memory tune is still live, Ctrl+F5 then reloads defaults from the empty disk file.

**Fix** (pick one):

1. Run the game's launcher **as administrator** (easiest).
2. Move the game to a non-Program-Files location (e.g. `D:\Games`).
3. Grant your Windows user **Modify** permission on the game folder.

0.4.4 will fall back to `%AppData%\wiz3D\<ExeBaseName>\UserProfile.xml` when the game folder isn't writable, with a loud "save fell back to …" toast so the user sees it happen.

## Ctrl+F5 reset something I didn't want reset

Ctrl+F5 reloads **from disk**. Anything you tuned that hasn't been auto-persisted to `UserProfile.xml` is thrown away.

- **Separation, convergence, depth-assist mode, auto-convergence budget, preset-switch, StereoActive** — these auto-save ~5s after you stop adjusting. Ctrl+F5 keeps them. If you Ctrl+F5 immediately after an adjustment, the deferred write may not have fired yet — pause a beat first.
- **ShaderHunter Mono CRCs** — these save when you press Numpad 4 inside Hunter. If you didn't press Numpad 4, the mono-ing doesn't survive Ctrl+F5.

## Stereo looks wrong (inverted / cross-eyed / flat)

- **Inverted depth** — things sticking out of the screen that should be inside, or vice versa. Set `<SwapEyes Value="1"/>` in `UserProfile.xml` for this game, or add the game-specific profile override in `BaseProfile.xml`.
- **Flat / monoscopic** — stereo turned off? Press **Numpad *** to toggle. If it stays flat, check `wiz3D_Config.xml` for `<StereoActive Value="1"/>`.
- **UI floats at wrong depth** — standard per-game ShaderFix territory. Enter ShaderHunter (**Ctrl+Numpad 0**), cycle shaders with Numpad 1/2, press Numpad 4 on the UI one(s) to mark them mono. See [ShaderHunter](ShaderHunter).

## Depth changed after updating, or the screen plane moves by itself

Builds with the current stereo controls (see [Hotkeys → What the numbers mean](Hotkeys#what-the-numbers-mean)) behave differently from older ones:

- **Depth is stronger.** The default separation is 5% of the screen width, several times what most old settings gave. Lower it with **Numpad -**; it is one value for the game, whichever preset is active.
- **Your old separation is gone.** An old `UserProfile.xml` keeps each preset's convergence, but the separation starts at 5%. Retune it once; it is saved again.
- **Numpad 7 / 8 / 9 now pick a screen plane, not a depth strength.** Preset 1 is the game's tuned convergence (or 10), Presets 2 and 3 are half and double of it, and games start on Preset 1.
- **The screen plane moves on its own.** That is auto-convergence, now on by default: it pulls the screen plane in when something comes close. Press **Numpad /** twice to turn it off for the current preset, or lower or raise how much pop-out it allows with **Alt + Numpad -** / **+**.
- **Convergence no longer makes the background shallower.** Use separation for overall depth and convergence only to choose what sits at the screen.
- **First-person weapons, 3D menus and UI drawn with their own projection** now get the same separation as the scene, so they can sit at a different depth than before. Per-game fixes (`Multiplier`, `<Mono>`) still apply.
- **DX10 games** now respond to the convergence keys.

**A DX9 game renders wrongly or crashes since updating**: to read depth, wiz3D now creates the game's presented-size depth buffer as a texture it can sample, whether or not depth assist is on, so that switching depth assist or the laser sight on mid-game works without a restart (while both are off, nothing is read). Games that copy their depth buffer themselves are the likely trouble: a copy *from* it is redone by wiz3D (depth only, stencil not copied), but a copy *into* it cannot be done and fails, and `wiz3D_Logs\wiz3D_proxy.log` next to the game (and DebugView) then shows once `[wiz3D] DX9 depth assist: the game copies depth (StretchRect) into a depth surface made sampleable for depth assist, which D3D9 cannot do, so that copy fails; …`. Add `<DepthAssistDepthBuffer Value="0"/>` to the game's profile and restart the game to stop the substitution; depth assist and the laser sight then use only the image comparison at the centre of the screen. The same switch turns off depth-buffer reading for depth assist on DX11 and Vulkan. It does not affect a DX11 game profile's HUD-at-scene-depth fix, which still copies the depth buffer.

## Mouse cursor visible on both eyes / misaligned in SBS or SR

Known gap. The game's OS-level hardware cursor renders *after* the SBS / Weave composite, so it lands over the whole screen width rather than aligned to either eye's half. A per-eye cursor layer is planned for 0.5.0 (basic: hide OS cursor, draw a stereo-correct one at screen depth; advanced: depth-aware so it sits at scene depth under the pointer).

Software cursors (ones drawn as part of the scene by the game itself) are per-game ShaderFix territory.

## "Game runs but no 3D effect at all"

- OSD not showing → wrapper didn't load. Check you copied the right DLLs; some games bundle their own `d3d9.dll` that takes precedence.
- OSD shows but no depth → `<StereoActive Value="0"/>` somewhere; press Numpad *.
- OSD shows, stereo on, but both eyes look identical → some engines bypass the standard constant-buffer layout. This is where per-game ShaderFixes / the DX11 Feature Engine come in.

## Vulkan game shows no 3D (layer not loading)

Symptom: a Vulkan game runs completely flat. No wiz3D OSD at all. Katanga stays on its demo slideshow. VRScreenCap sees only mono. Every sign is that wiz3D never engaged.

The most common cause is **process elevation + the Vulkan loader's security model**. The Vulkan loader reads implicit layers from two places:

- `HKCU\Software\Khronos\Vulkan\ImplicitLayers` (per-user, no admin needed to write; wiz3D's default location for non-elevated processes).
- `HKLM\Software\Khronos\Vulkan\ImplicitLayers` (machine-wide, admin needed to write; wiz3D writes here when the current process is elevated).

**When the game process is elevated, the Vulkan loader ignores HKCU and only reads HKLM.** A process is elevated in any of these cases:

- You right-clicked and picked "Run as administrator"
- The game's `.exe` has "Run this program as an administrator" set in Compatibility properties
- Steam itself is launched elevated (child processes inherit)
- **UAC is off** on an administrator account (every process effectively runs with an elevated token in that case)

The last one is the surprise. A user who disables UAC thinking it will reduce friction ends up breaking HKCU implicit layers for every Vulkan game they launch.

**Fix on wiz3D 0.5.2 and later**: wiz3D now auto-detects elevation at layer-load time and registers in HKLM instead, so the loader will find it. You should not have to do anything manually - just launch the game once with the new build and stereo will engage. A `[wiz3D]` line in DebugView reports the path chosen (see below).

**Fix on wiz3D 0.5.1 and earlier**: pick one:

1. Turn UAC back on (Windows Settings → "Change User Account Control settings" → default position "Notify me only when apps try to make changes"), then restart Windows. Launch the game normally.
2. Remove the "Run as administrator" compatibility flag from both the game EXE and from Steam.
3. Install the no-proxy vulkan-1.dll setup (see [API-Vulkan](API-Vulkan#install-path)): put the wiz3D `vulkan-1.dll` proxy next to the game's `.exe`. That path doesn't go through the registry at all and works regardless of elevation.

**Diagnosis**: run DebugView (SysInternals) while the game launches. On 0.5.2+ wiz3D writes one of:

- `[wiz3D] Vulkan implicit layer: vulkan-1.dll proxy already next to game EXE; no registry write needed.`
- `[wiz3D] Vulkan implicit layer: process is elevated. … registering in HKLM instead so the layer actually loads.`
- `[wiz3D] Vulkan implicit layer: registering in HKCU (non-elevated, per-user, no admin needed).`

If you see **no `[wiz3D]` line at all**, our layer never loaded. Check that the game actually uses Vulkan (some titles support both DX11 and Vulkan and default to DX11), and check that the game's EXE name matches a profile in `BaseProfile.xml` or you have your own `UserProfile.xml` entry for it.

## HD3D or 3D Vision Direct doesn't engage

- Check `NativeProfile.xml` (next to the game exe) has a matching `<Profile Name="GameExeName.exe">` entry with the right `NativePath`.
- HD3D only works on **AMD GPUs** with HD3D-capable drivers.
- 3D Vision Direct is an NVIDIA path but **does not drive shutter glasses directly** — it's a compositor. For modern NV3D glasses output use the **NV3D** OutputMode (0.5.0+) which drives NV3D-Lib.

## Logs

Logs live next to the game exe under `wiz3D_Logs/`. When filing an issue, include:

- `wiz3D_Logs/*.log` from the run that reproduced the problem.
- Your `UserProfile.xml` (if you have one for the game).
- wiz3D version, GPU, GPU driver, OS, output mode you were using.

## Still stuck?

- GitHub Issues: https://github.com/Stereopticon-Org/wiz3D/issues
- Include the log files, version info, and a 30-second description of the symptom.

# Profiles

wiz3D reads three XML files on start:

| File | Lives next to | What it holds | Who edits it |
|---|---|---|---|
| **BaseProfile.xml** | wiz3D DLLs (shared install) | Shipped per-game ShaderFixes + default knobs for every known title | wiz3D project (PRs welcome) |
| **UserProfile.xml** | the **game's exe** (0.4.3+) | Your personal overrides for this game — tuned separation and auto-convergence budget, convergence and depth-assist mode per preset, plus `<Mono>` entries saved via Numpad 4 | You, in-game (hotkeys auto-save) |
| **NativeProfile.xml** | the **game's exe** (0.4.3+) | Whether a game should use HD3D / NvDirectMode / SR instead of the normal Stereo-Injector | You + wiz3D ships a seed list |

`UserProfile.xml` **always wins** over `BaseProfile.xml` for the same game. ShaderFixes merge (both files' fixes apply); scalar knobs override (UserProfile replaces BaseProfile).

## Location migration (0.4.3)

Up to 0.4.2 both `UserProfile.xml` and `NativeProfile.xml` lived under `%AppData%\wiz3D\`. From 0.4.3 they live **next to each game's exe**. Benefits:

- Per-game isolation — a fix for TinTin can't leak into Crysis.
- Discoverability — users expect profiles alongside the install.
- The Numpad 4 "saved to…" toast points at a path one Alt-Tab away.

Migration: if the game-folder file doesn't exist on first launch but the legacy `%AppData%\wiz3D\` one does, we copy it over automatically. Subsequent saves write to the new location.

## BaseProfile.xml schema (abridged)

```xml
<Profiles>
    <Hotkey name="StereoBaseIncrease" value="107"/>
    ...
    <Profile Name="Default">
        <!-- global defaults, inherited by any game without a specific block -->
    </Profile>
    <Profile Name="MyGame.exe">
        <Pixel>
            <!-- pixel-shader primitives, keyed by CRC -->
            <Shader CRC="0xDEADBEEF" Mono="true"/>
            <Shader CRC="0xCAFEBABE" ConvergenceShift="-0.05"/>
        </Pixel>
        <Vertex>
            <Shader CRC="0x12345678" Multiplier="0.5"/>
        </Vertex>
        <Weapon MaxZ="0.5" Multiplier="0.3"/>
    </Profile>
</Profiles>
```

Full primitive catalogue: see [ShaderFixes](ShaderFixes) and `docs/SHADER_FIXES.md` in the repo.

## UserProfile.xml schema

Written by the wrapper. Hand-editing is fine (useful for backing up a good set of knobs), but keep the shape.

```xml
<UserProfile>
    <Profile Name="MyGame.exe">
        <ShowWizardAtStartup Value="0"/>
        <SwapEyes Value="0"/>
        <LaserSightEnable Value="0"/>
        <StereoActive Value="1"/>
        <Separation Value="0.05"/>
        <AutoConvergenceBudget Value="0.025"/>
        <Presets Active="0">
            <Preset Index="0">
                <Convergence Value="10"/>
                <DepthAssist Value="AutoConvergence"/>
            </Preset>
            <!-- Preset Index="1" and "2" similarly -->
        </Presets>
    </Profile>
</UserProfile>
```

| Element | Meaning |
|---|---|
| `<Separation>` | One per game, outside the presets: depth strength, the disparity of something at infinity as a fraction of the screen width (0.05 = 5%, the default; 0 to 0.25). Written as a positive number; a negative one is read as positive. A preset with a negative convergence (a game whose depth runs the other way) renders it negative. |
| `<AutoConvergenceBudget>` | One per game, outside the presets: how far the nearest object may pop out, per eye, as a fraction of one eye's image width (0.005 to 0.10, default 0.025). |
| `<Convergence>` | Per preset: distance of the screen plane, in the game's world units (multiples of the near plane in DX9 games that draw only through vertex shaders). 0 is ignored. Negative for the few games whose depth runs the other way; such a preset gets no depth assist. |
| `<DepthAssist>` | Per preset: `AutoConvergence`, `AutoFocus` or `Off`. |
| `<Presets Active>` | The preset in use at start (0, 1 or 2; 0 when absent). Read from `UserProfile.xml` only. |

Layering is per element: `wiz3D_Config.xml`, the game's profile, then your `UserProfile.xml`, each change only the elements they name; everything else keeps what the earlier layers gave it. Preset 0 is the base. Wherever no layer names preset 1's or preset 2's convergence, it is set to half (preset 1) or double (preset 2) of preset 0's once every layer is read, and wherever none names their `<DepthAssist>` they take preset 0's. The shipped `wiz3D_Config.xml` defines only preset 0, so a game without a profile gets 10 / 5 / 20, and a game profile that tunes preset 0 gets its tuned value, half and double.

If you keep a `wiz3D_Config.xml` from an older wiz3D whose `DefaultProfile` defines all three presets, those count as set: presets 1 and 2 then stay at that file's values (10 after conversion) instead of half and double. Take the `<Presets>` block from the new `wiz3D_Config.xml`, or delete presets 1 and 2 from yours.

See [Hotkeys](Hotkeys#what-the-numbers-mean) for what the values do in game.

In a shader entry, `ConvergenceShift="x"` still works: it gives that shader the convergence `1 / (1/convergence + x)`, leaving its separation alone. The old global `<ConvergenceShift>` and `<SeparationScale>` elements are no longer used, and `VKSeparationScale` no longer changes the depth strength of Vulkan games.

### Profiles from older versions

The old preset elements, `<StereoBase>`, `<One_div_ZPS>` and `<AutoFocusEnable>`, are still read in a preset that has no `<Convergence>`, and converted when the profile loads:

- Convergence becomes `1 / One_div_ZPS` exactly (`One_div_ZPS` squared in profiles that set `VertexShaderModificationMethod` 2), so the screen plane stays where you had it.
- The old separation is not carried over: the game gets the default 5% (or the game profile's `<Separation>`). The old value cannot be converted without the game's field of view, and old tunings were mostly far weaker than the new default. Retune with **Numpad +** / **-**. If every old preset in the file had `StereoBase` 0 (stereo depth switched off), the separation becomes 0.
- An old file holds all three presets, so each keeps its own converted convergence; none is set to half or double. The active preset saved in the file is kept.
- `AutoFocusEnable` 1 becomes `AutoFocus`; 0 becomes `AutoConvergence`, the new default.
- The global `<ConvergenceShift>` is dropped.

The next save (about five seconds after any change) writes the converted values back in the new form, and the old elements are gone from the file. An older wiz3D build does not read the new elements, so if you go back to one, that game uses the shipped profile's values and your tuning from the new build is lost. Keep a copy of `UserProfile.xml` if you may downgrade.

### What auto-saves vs what doesn't

| Knob | Auto-saves when you change it? | Keybind |
|---|---|---|
| Separation | ✅ (deferred write ~5s) | Num +/- |
| Preset convergence | ✅ | Shift+Num +/- |
| Preset depth-assist mode | ✅ | Num / |
| Auto-convergence budget | ✅ | Alt+Num +/- |
| StereoActive | ✅ | Num * |
| SwapEyes | ✅ | config only (no hotkey) |
| Active preset | ✅ | Num 7/8/9 |
| ShaderHunter Mono CRCs | ✅ on Numpad 4 (that *is* the save) | Num 4 while in Hunter |

The convergence that auto-convergence or autofocus computes while you play is never saved; only your own value is.

## NativeProfile.xml schema

```xml
<NativeProfiles Version="1">
    <Profile Name="MaxPayne3.exe">
        <StereoActive Value="1"/>
        <NativePath Value="NvDirectMode"/>
    </Profile>
    <Profile Name="DXHRDC.exe">
        <StereoActive Value="1"/>
        <NativePath Value="HD3D"/>
    </Profile>
</NativeProfiles>
```

`NativePath` values: `HD3D`, `NvDirectMode`, `SR` (0.5.0+). Matched by exe basename.

Used by the HD3D and NvDirectMode proxies to decide whether to engage for a given game — avoids them trying to do anything on titles that don't support those native paths.

## Hot reload (Ctrl+F5)

Both `BaseProfile.xml` and `UserProfile.xml` can be edited in a text editor while the game is running. Hit **Ctrl+F5** and the wrapper re-parses both at the next frame boundary.

**Caution**: Ctrl+F5 also restores the separation, the presets and the auto-convergence budget from the snapshot captured at profile-load time. So any in-game hotkey tweak that hasn't yet auto-saved to `UserProfile.xml` is lost. See [Hotkeys → Profile reload](Hotkeys#profile-reload) for the exact semantics.

## Where logs go

Separate from profiles but useful to know:

- `wiz3D_Logs/` — all runtime logs (next to the game exe).
- `wiz3D_Logs/Shaders/Dump/` — DumpVS / DumpPS disassembly captures.
- `wiz3D_Logs/Shaders/Hunter/` — ShaderHunter Numpad 3 captures.
- `wiz3D_Logs/Screenshots/` — PrintScreen stereo screenshots.

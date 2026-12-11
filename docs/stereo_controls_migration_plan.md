# Stereo Controls Migration Plan: clip-space separation, one implementation

Status: implemented on branch `stereo-controls-clip-space`, built with the VS2022 (v143) toolset and unit-tested with the standalone tests; see [Tests and build](#tests-and-build). **Not yet run in any game.** The [Testing checklist](#testing-checklist) is what has to happen next. Written 2026-12-06, revised 2026-12-06 and 2026-12-09 after the owner's decisions (see [Decisions](#decisions)), and brought in line with the implementation on 2026-12-09. Everything under "Findings" was read from the source on `main` at `431c551f`; line references were re-checked against `1a26a57c`, which changed none of the stereo math. Findings are kept as the record of the starting point; where the conversion run corrected a count, the correction is noted in place.

## Summary

wiz3D stores stereo depth as an eye baseline in world units (`StereoBase`) and an inverse convergence distance (`One_div_ZPS`). Each backend turns those into a clip-space shift with its own formula, and the formulas have drifted apart. This plan replaces the stored pair with the clip-space pair used by NVIDIA 3D Vision, 3Dmigoto and the `dynamic3d` skill, and moves the math, the depth readback, the control loop and the crosshair placement into one shared implementation that every backend calls.

The plan was written as eight phases, with a live conversion of the legacy pair and an old-math switch so the picture could be compared at each step. In the implementation the phases were collapsed: no live-conversion scaffolding and no old-math switch were ever written, and the stored form switched directly to the clip-space pair. Depth readback (DX9, DX11, Vulkan), the auto-convergence and autofocus loops, the new storage, hotkeys and defaults, the converted profile corpus and the crosshair all landed together. [What was built](#what-was-built) lists where each part is.

## Goals

- One definition of separation and convergence, used by DX9 (and DX7/DX8 through it), DX10, DX11, Vulkan, the NvAPI bridge, the OSD and the profile files.
- Separation means the same thing in every game: background disparity as a fraction of screen width. It does not change when convergence or the game's field of view changes.
- Convergence means a distance, and changing it moves only the screen plane.
- Exact NVIDIA semantics for anything that speaks NVIDIA's convention: the NvAPI spoof and the `StereoParams` texture.
- Auto-convergence works on every backend, driven by the depth buffer, with one control loop, and is on by default.
- Autofocus stays as an alternative mode the user can select instead.
- The laser sight follows the `dynamic3d` design, with one placement function shared by all backends.
- Shipped profiles are converted once, statically. Convergence carries over exactly. Separation is not carried over: every game starts at the default and the user tunes from there.

## Non-goals

- Preserving each profile's tuned depth strength. That is left to the user.
- Changing how a backend finds matrices, patches shaders or duplicates draws. Only the numbers fed into those paths change.
- Changing which eye carries the shift. DX11 and Vulkan keep "left is the game's camera, right is shifted"; DX9 keeps `SeparationMode`.
- Per-shader `Multiplier`, `<Mono>`, `<Stereo>`, `ZNear` and `Weapon` semantics. They keep scaling the per-eye separation as they do now.
- HelixMod DX9 support. It is separate work and nothing here depends on it.
- Testing the legacy DX10 driver-interface path, or giving it depth readback. It gets the same math change as DX9 and nothing else.
- ControlCenter. It is left as it is.
- OpenGL and DX12. `S3DWrapperOGL` has no separation or convergence handling to migrate, and `S3DWrapper12` has no stereo math yet. Both should adopt the shared headers when they get there.
- Head tracking, output composition, and the output modes.

## The target model

Two values drive every frame. As built (decision 10), separation is one value per game and convergence one per preset; the plan first had both in each preset.

| Value | Meaning | Range |
|---|---|---|
| `separation` (s) | Total disparity of objects at infinity, divided by screen width. Unitless. Default 0.05. One per game, stored as a magnitude; a frame renders it with the sign of the active preset's convergence, so a game whose depth runs the other way (negative convergence) gets a negative s automatically. | 0 to 0.25 (hotkey clamp); divergence starts near IPD ÷ screen width |
| `convergence` (c) | Distance of the zero-parallax plane. One per preset: the three hotkey presets are convergence presets. | not 0; negative for the few games whose depth runs the other way |

Everything else is derived from those two.

```
per-eye clip separation e, by eye mode:
    symmetric   e_left = -s    e_right = +s
    right only  e_left =  0    e_right = +2s
    left only   e_left = -2s   e_right =  0

forward shift (every draw, every backend)      x_clip += e * (w - c)
shift in normalised device coordinates          e * (1 - c/w)
pixel shift of an overlay at depth z,
  in an eye image W pixels wide                 dx = e * (1 - c/z) * W/2
view-space camera offset for that eye           t  = e * c / P00      (along camera right)
```

`P00` is the projection's x scale, `1 / tan(half horizontal FoV)`. It appears only where a physical camera position is needed (right-eye camera constants, inverse-matrix patches, ray reconstruction). The forward shift needs no projection scale at all, which is why FoV stops mattering once a preset is in this form.

Two consequences to keep in mind while implementing:

- The eye baseline is no longer a constant. It moves with convergence and with FoV. Anything that treats it as fixed needs an audit (`dynamic3d` §6.2; the sites are the camera-offset users in each backend).
- Convergence no longer limits total depth. Today, pushing convergence out shrinks background disparity as a side effect; afterwards it will not. Release notes must say so.

### The unit of convergence

Convergence is in whatever unit the shift is computed in. On DX10, DX11, Vulkan and DX9 games that hand the driver a projection matrix, that is clip-space w, which is view depth in the game's world units.

DX9 games that draw only through vertex shaders (the common case) are different. The driver does not know their projection, so the injected code builds the shift from clip z and w together:

```
x_clip += e * (w - C * (w - z_clip))
```

For a game whose near plane is n, and whose far plane is much further than its near plane, this equals `e * (w - C*n)`: the same clip-space formula, with convergence counted in multiples of the game's near plane. (The exact statement, true for any near and far plane, is that the shift after the perspective divide is `e * (1 - C * (1 - depth))`.) Separation is exactly the clip-space value. The convergence number is still a distance that only moves the screen plane; it is just not in world units for those games. Nothing compares convergence between games, so this costs nothing, and it buys two things: legacy presets convert without knowing the game, and the shift is an exact linear function of the stored depth value, so depth readback needs no projection either (see [Depth readback](#depth-readback)).

## Findings

These are the facts the plan is built on. File references are to `main` at the commit above.

### What the stored values mean today

`CameraPreset` holds `StereoBase` (S), `One_div_ZPS` (r), `AutoFocusEnable` and `One_div_ZPS_Saved` ([GlobalData.h:98-105](../S3DAPI/GlobalData.h#L98-L105)). A global `ConvergenceShift` and `SeparationScale` sit beside them. Write k = S × r × `SeparationScale`; this is what `wiz3D_GetEffectiveEyeShift()` returns ([GlobalData.h:756](../S3DAPI/GlobalData.h#L756)).

Every backend's shift can be rewritten as `x_clip += e * (w - c)`. What e and c work out to differs by path:

| Path | Per-eye-pair shear (2s) | Convergence c | Notes |
|---|---|---|---|
| DX11 COM-wrap | k × P00 of the matrix being patched | 1/r | Right eye only. [Context11Proxy_Main.cpp:1171-1174](../S3DWrapper10/Context11Proxy_Main.cpp#L1171-L1174) |
| DX10 COM-wrap | k × m[0][0] | none | Shear only, no convergence term at all. `Device10Proxy_RHW.cpp`, `Buffer10Proxy.cpp:238` |
| Vulkan, shader path | k × camera P00, or k × `VKSeparationScale` until one is found | 1/r + `ConvergenceShift`, clamped at 0 | [StereoParams.cpp:226-236](../S3DWrapperVK/StereoParams.cpp#L226-L236) |
| Vulkan, constants path | k × `VKSeparationScale` × P00 of each block | 1/r, sign kept, no `ConvergenceShift` | `Constants.cpp:549-550, 1328-1330` |
| DX9, game supplies a projection | k × that projection's P00 | 1/(r × viewport MaxZ), world units | [BaseStereoRenderer_Main.cpp:1526-1587](../S3DWrapper9/BaseStereoRenderer_Main.cpp#L1526-L1587) |
| DX9, shader-only game (the default) | k × 1.9626 ÷ aspect ratio | 1/(r × MaxZ), in multiples of the game's near plane | Uses a synthetic 54° projection with near = 1, so the shift is already independent of the game's FoV. Same lines, branch at 1556. |
| DX9, patch method 2 (2 profiles) | S × multiplier, no r, no P00 | (r + shift)² | [DX9ShaderConverter.cpp:586-592](../S3DWrapper9/DX9ShaderConverter.cpp#L586-L592), `BaseStereoRenderer-inl.h:181-185` |
| Legacy DX10 driver-interface path | k × 1.9626 ÷ aspect ratio | 1/r, unit not traced | The same A and B code as DX9, always with the synthetic projection ([D3DDeviceWrapper.cpp:1421-1504](../S3DWrapper10/D3DDeviceWrapper.cpp#L1421-L1504)). Compiled in, but never runs unless `UseCOMWrap=0` is set by hand. `AdapterFunctions.cpp:758, 806` |

The two DX9 rows are derived from the code, not measured. `UpdateProjectionMatrix` sets `A = ∓(S/2) × r` and `B = ±(S/2) ÷ MaxZ` ([BaseStereoRenderer_Main.cpp:1629-1643](../S3DWrapper9/BaseStereoRenderer_Main.cpp#L1629-L1643)), adds them to a "driver projection" DP, and multiplies by DP's inverse. The injected `dp4 oPos.x, pos, {1, 0, m31, m41}` then receives `m31 = -B × DP11 ÷ (n × Q)` and `m41 = A × DP11 + B × DP11 ÷ n`, with n and Q taken from DP. When DP is the game's own projection the z terms cancel and the result is `e × (w - c)` in world units. When DP is the synthetic one (n = 1), they do not cancel and the game's own near plane is left in the convergence term. `TestsPack/StereoControlsTest` confirms both numerically.

### What already agrees with the target

- The DX11 and Vulkan per-draw code is already written as `sep * (w - conv)`. The comment at `Context11Proxy_Main.cpp:903` says so, and so does `S3DWrapperVK/README.md:20-22`.
- `wiz3D_GetEffectiveEyeShift()` is the single source of k for about 40 DX11 and Vulkan call sites.
- `FeatureStereoTexture` already publishes a 3D Vision style `StereoParams` texture with `(sep, conv)` in row 0.
- `Shared/StereoMatrix.h` is already a header shared by DX11, Vulkan and a standalone test (`TestsPack/StereoMatrixTest`, built by `run.bat`, not in CI).
- DX7 and DX8 are translators onto the DX9 wrapper and contain no stereo math.
- DX11 already finds the scene's depth target and its projection's z row for every game, with no profile, and copies the depth for sampling. The HUD-at-scene-depth feature does this ([FeatureHudSceneDepth.cpp:146-171, 206-215](../S3DWrapper10/FeatureHudSceneDepth.cpp#L146-L171)).
- The DX9 wrapper already owns the left and right depth surfaces and probes for sampleable depth formats (INTZ, DF24, RAWZ) at `BaseStereoRenderer_Utils.cpp:2164-2191`. That path is debug-only today.

### How autofocus works today

Autofocus does not read depth. `ShiftFinder` compares a strip at the centre of the finished left and right images (512 × 64 by default) and finds the horizontal offset at which they match best. That offset is the disparity of whatever is at the centre of the screen. `AutoFocus::UpdateZPS` then nudges `One_div_ZPS` until that disparity returns to the value it had when autofocus was switched on ([ImageProcessing.cpp:9-52](../S3DAPI/ImageProcessing.cpp#L9-L52)).

So it holds the object under the crosshair at a fixed depth. It does not protect against near objects elsewhere on screen, it has nothing to lock onto when the centre is untextured, and it writes its result into the preset.

It is wired on all three backends: DX9 (`BaseSwapChain.cpp:1727`, `BaseStereoRenderer_Main.cpp:302-305`), DX11 (`SwapChain11Proxy.cpp:745-775`) and Vulkan (`Composite.cpp:393`, `AutoFocusVK.cpp`). `wiki/API-Vulkan.md:65` still says it has no effect under Vulkan; either that page is stale or the Vulkan wiring is not finished. None of the three was run for this plan.

### Inconsistencies the migration removes

| # | What | Where |
|---|---|---|
| 1 | The convergence hotkey changes background disparity. Shift+Num± steps `One_div_ZPS` by "4 px of far-field shift". | `KeyboardHook.cpp:229-252` |
| 2 | `ConvergenceShift` (Alt+Num±) has three meanings: added to r in DX9, added to distance in Vulkan's shader path only, and no rendering effect at all on DX10/DX11 COM-wrap (the OSD still shows it changing). | `BaseStereoRenderer_Main.cpp:1298`, `StereoParams.cpp:227`, `OSDRenderer.cpp:619` |
| 3 | Vulkan carries three effective separations and three different eye offsets, which agree only when `VKSeparationScale` is 1 and one P00 is in play. | `StereoParams.cpp:232-236`, `Constants.cpp:1328-1330`, `FsPatch.cpp:1551`, `ComputeRemap.cpp:2058` |
| 4 | DX11 has two unconnected "camera P00" channels; the right-camera feature's value never reaches the core paths that need it. | `Context11Proxy.cpp:160, 357` |
| 5 | The DX11 modified-vertex-shader path bypasses the shared getter: raw `StereoBase`, `(r + shift)²`, no `SeparationScale`. | `Context11Proxy.cpp:392-409` |
| 6 | `Wiz3D_StepConvergence` adds ±1.0 straight to r, a step documented as pixels. `Wiz3D_SetConvergence` changes background depth, which NVIDIA's call does not. `SetSeparation` 0..100% maps to a `StereoBase` of at most 0.8 while profiles go to 40. | `Wiz3DStereoApi.cpp:86-123` |
| 7 | Two files named `Wiz3DStereoApi.cpp` (DX9, DX10/11) and three OSD copies each hard-code `StereoBase / 0.008`. | `S3DWrapper9`, `S3DWrapper10`, `S3DWrapperVK` |
| 8 | Autofocus writes its result into the preset, so it is saved to `UserProfile.xml` five seconds later and overwrites the user's convergence. On Vulkan its own write also invalidates its hold value. | `ImageProcessing.cpp:40`, `AutoFocusVK.cpp:338-348` |
| 9 | The Vulkan laser sight ignores the scene. In side-by-side modes it sits at a fixed pop-out of convergence ÷ 5; in every other mode at the screen plane. | `LaserSightVK.cpp:268-270`, `laser_sight.comp:60-77` |
| 10 | The DX9 laser sight in current use applies no shift. The DX11 one uses the raw correlator value with no smoothing and no rescale from eye-buffer pixels to output pixels. | `LaserSightRenderer9.cpp:117-167`, `SwapChain11Proxy.cpp:818-828` |
| 11 | HUD-at-scene-depth and clip-space sprites clamp near shift at a hard-coded 0.25 world units, which means something different in every game. | `FeatureHudSceneDepth.cpp:234`, `Context11Proxy_RHW.cpp:267` |
| 12 | `EyeShiftSign()` is skipped in `FeatureHudDepth`, the replay path and all DX10 sites. Per-shader `ConvergenceShift` is honoured when patching constant buffers but not in the pre-transformed-vertex paths or the profile features. | `FeatureHudDepth.cpp:70`, `Context11Proxy_Modified.cpp:1615` |

### Profile corpus

`BaseProfile.xml` has 341 profiles: 144 with no preset, 193 with one, 4 with three. Of the 193, 189 define only preset index 0 while the active preset defaults to 1, so those values are only seen after the user presses Num 7.

Across the 199 live presets, measured with a script for this plan:

- Convergence (1/r) runs from 0.5 to 741, median 10.
- Converted numerically at a 90° field of view, separation would have a median of 0.8% of screen width. 135 presets come out under 1%, and four come out above 15% (the largest is 188%). Today's tuned values are therefore far weaker than the new 5% default, and a few are not usable as clip-space values at all.
- 6 presets have a negative `One_div_ZPS` (Freelancer, LOTR Online, Overlord 2, Portal 2, ARMA, Wolfenstein 2009). None is exactly zero. 2 presets have `StereoBase` 0.
- 6 profiles set `SeparationScale` (0.005 to 10). 2 set `VKSeparationScale` (Cemu 1.2063, described as the game's P00; one other at 0.5 as a strength trim).
- 1 profile uses per-shader `ConvergenceShift` (S.T.A.L.K.E.R., on the weapon).
- 3 profiles ship with autofocus on (Freelancer, Dragon Age 2, Sims 2 EP1).
- `Config.xml` overrides the built-in presets with S = 0.16, r = 0.1 for all three, which works out to about 0.8% separation at convergence 10.

Corrected by the conversion run (`tools/convert_stereo_presets.py`): there are 205 live presets, not 199. 199 set both `StereoBase` and `One_div_ZPS`; 6 set only one of them (Tomb Raider Anniversary, Underworld and Legend, and three in Max Payne 3) and were completed from the legacy `Config.xml` defaults. Freelancer has two profiles, so the negative `One_div_ZPS` count is 7 presets in 6 games and the autofocus count 4 presets in 3 games. The 2 method-2 profiles define no preset, so no convergence was squared. Of the 6 `SeparationScale` profiles, 2 had a preset that used it (Sid Meier's Railroads 10, Burnout Paradise 0.3), and none changed a sign. One more legacy preset sits inside a comment and was left as it is.

`UserProfile.xml` has `Version="1"`. A file with a higher version is discarded whole by the current reader, and saves then do nothing. There is no upgrade mechanism.

## Design

### Shared code

| File | Contents |
|---|---|
| `Shared/StereoControls.h` (new, header-only) | The canonical struct, the eye-mode helper, forward shift, pixel shift, camera offset, the legacy conversion functions, and the function that produces DX9's A and B terms from the canonical pair. Pure math, no dependencies, so the standalone tests can include it. |
| `Shared/DepthSource.h` (new, header-only) | The stored-depth-to-inverse-distance map, and the statistics run on the read-back grid (nearest percentile, centre median). |
| `Shared/AutoConvergence.h` (new, header-only) | The auto-convergence loop from `dynamic3d` §4 and the autofocus loop. Pure math with explicit state. |
| `Shared/CrosshairPlacement.h` (new, header-only) | Aim-depth smoothing and per-eye crosshair position. |
| `S3DAPI/GlobalData.h` | `CameraPreset` gains `Separation`, `Convergence` and `DepthAssist` (off, auto-convergence or autofocus). As built (decision 10), `CameraPreset` holds only `Convergence` and `DepthAssist`, and `DataInput::Separation` is the game's one separation. One function, `wiz3d::stereo::Snapshot()`, copies the input state and returns a per-frame record. As built it takes no lock (each field is one aligned value, so a hotkey press lands between two snapshots at worst) and lives in `S3DAPI/StereoFrame.h/.cpp`. |
| `S3DAPI/StereoFrame.cpp` | As built, the NvAPI bridge's units and steps (`Nv*` functions) and the status-line formatter (`FormatOsdStatus`) live here. The two `Wiz3DStereoApi.cpp` files (DX9, DX10/11) stayed where they were and became thin callers of the `Nv*` functions; the three OSD renderers call `FormatOsdStatus`. No `S3DAPI/Wiz3DStereoApi.cpp` or `StereoOsdText.cpp` was created. |

The per-frame record is the only thing backends read:

```cpp
struct StereoFrame {
    float separation;         // canonical s
    float convergenceManual;  // the preset value
    float convergence;        // what to render with: manual, or the depth-assist result
    float eyeSepLeft, eyeSepRight;   // e per eye for this backend's eye mode
    float budget;             // the auto-convergence budget (added in the implementation)
    int   depthAssist;        // the active preset's mode (added in the implementation)
    bool  active, swapEyes;
};
```

Auto-convergence and autofocus publish their convergence (`PublishAssistConvergence`), which the next snapshot puts in `convergence`; they never touch the preset. That fixes finding 8 by construction. As built, a published value is dropped only when the active preset's mode or the sign of its convergence changes (or the loop publishes nothing). A preset switch, Ctrl+F5 and a profile reload keep it, because the backend's loop carries on across them and dropping it would flash one frame at the manual value. What the snapshot renders from it is `AssistedConvergence`: for auto-convergence never above the current manual value (its ceiling); for autofocus the manual value until the loop has published under the current manual convergence (it records its ratio again after a manual change).

### Converting legacy presets

One static rule, applied by a one-off script to `BaseProfile.xml` and `Config.xml`, and by the reader to any legacy preset it meets in a `UserProfile.xml`:

| New value | From |
|---|---|
| `Convergence` | `1 / One_div_ZPS`, sign kept. This is exact on every path, because convergence never depended on FoV. On DX9 the number keeps the unit it already had (world units, or near-plane multiples for shader-only games). Under `VertexShaderModificationMethod` 2, whose injected code squared it, `One_div_ZPS²`. |
| `Separation` | Not converted: the legacy magnitude is discarded and the game keeps the separation the lower layers give it (0.05 from `Config.xml` unless its profile sets one). Its sign is no longer stored; it follows the convergence's. One exception: a layer (a profile, an engine block, a user file) whose legacy presets all have `StereoBase` 0 rendered no depth, so the game's separation becomes 0 (the script writes `<Separation Value="0"/>` next to the presets; two base profiles, Brothers in Arms Road to Hill 30 and Sims 2 EP1). `SeparationScale` is read and ignored. |
| `DepthAssist` | Autofocus where `AutoFocusEnable` was 1 (four presets in three games). Auto-convergence everywhere else, which is the new default. |

Why the legacy separation magnitude is discarded and not converted: converting it needs each game's field of view, which is only known at run time, and the numbers it would produce are a median of 0.8% with outliers up to 188%. Profiled games would start at a sixth of the depth of unprofiled ones. Starting every game at the same 5% is consistent, needs no per-game knowledge, and matches the decision that depth strength is the user's to tune. If numeric conversion is ever wanted, it is one line in the script (`S × r × scale × P00_assumed / 2`).

A legacy user file carries all three presets, so all three get converted convergences and none is derived from preset 0 (see [Storage](#storage)). Under `VertexShaderModificationMethod` 2 the squared value loses the sign of `One_div_ZPS`; no shipped preset is affected.

What is dropped:

- `SeparationScale` (a strength trim; separation does that job now). It is read and ignored, and the script removes it.
- Global `ConvergenceShift`, `One_div_ZPS_Saved`, and the viewport MaxZ factor in DX9 (assumed 1).
- `VKSeparationScale` as a separation multiplier. It remains only as the stand-in P00 for the camera offset when no camera projection has been detected.

Per-shader `ConvergenceShift` (one profile) is kept and read as a per-shader convergence: `1 / (1/c + shift)`.

The plan had the frame record filled by converting the legacy pair live during the refactor, as scaffolding. That was not built: the stored form switched directly. `FromLegacy` / `FromLegacyDx9` (the live conversion) exist in `Shared/StereoControls.h` only so `StereoControlsTest` can prove the old and new math agree.

### Storage

As built: `<Preset>` holds `<Convergence Value>` and `<DepthAssist Value>` (`Off`, `AutoConvergence` or `AutoFocus`). Two per-game values sit outside the presets, next to each other: `<Separation Value>` (default 0.05; written as a magnitude, a negative value is read as its magnitude, clamped to 0.25) and `<AutoConvergenceBudget Value>` (default 0.025). Both defaults are in `Config.xml`, whose `DefaultProfile` now defines only preset 0 (convergence 10, auto-convergence).

Layering is per element, not per preset: each layer (`Config.xml`'s `DefaultProfile`, the base or community profile, the user profile) changes only the elements it names, and an element it leaves out keeps what the lower layers gave. (The plan's "takes the defaults" and "the last layer wins as a whole" were wrong; the legacy reader also layered element by element.) Once every layer is read, preset 0 is the base: wherever no layer named preset 1's or preset 2's `<Convergence>`, it becomes half (preset 1) or double (preset 2) of preset 0's, magnitude clamped and sign kept, and wherever no layer named their `<DepthAssist>`, they take preset 0's. This is a load-time default only: editing preset 0 later does not move the others, and the writer saves all three presets in full. So an unprofiled game gets 10 / 5 / 20, a profile that defines only preset 0 (189 base profiles) gets tuned / half / double, and the game starts on preset 0 (`ActivePreset` defaults to 0) unless the user file's `<Presets Active>` says otherwise. A user who keeps an older `wiz3D_Config.xml` whose `DefaultProfile` defines three presets gets tuned / 10 / 10, because those slots count as set.

The reader accepts either the new elements or the old ones per preset (the old ones only where the preset has no `<Convergence>`), converts old ones with the rule above once every layer is read, and always writes the new form: `<Separation>`, `<AutoConvergenceBudget>`, and all three presets with both elements. `<Presets Active>` is read from the user profile only; a user file without it starts on preset 0.

`Version` stays at 1. Bumping it would make an older build discard the user's whole file. Once a preset is saved in the new form the old elements are not written, so a downgrade falls back to the base profile's values for that game. That loss is acceptable and should be in the release notes.

### Controls

| Control | Today | After |
|---|---|---|
| Num ± | `StereoBase` ± 0.004, ramping | The game's `separation` ± 0.0025 with the same ramp, clamped 0 to 0.25, whichever preset is active |
| Shift+Num ± | r ± (4 px ÷ width ÷ `StereoBase`) | The active preset's `convergence` × or ÷ 1.02 with the same ramp, sign kept. A multiplicative step is the only one that works across games whose convergence runs from 0.5 to 740. |
| Alt+Num ± | `ConvergenceShift` | Auto-convergence budget ± 0.0025, clamped 0.005 to 0.10. Saved per game. |
| Ctrl+Alt+Num ± | `ConvergenceShift` | Retired |
| Num / | Toggle autofocus | Cycle depth assist: auto-convergence, autofocus, off. The OSD names the mode. |
| Ctrl+Num / | Laser sight | Unchanged binding, new placement |
| Num 7 / 8 / 9 | Select a preset (separation, convergence, autofocus) | Select a convergence preset: the base (preset 0, active at start), half, double by default |
| Ctrl+F5 | Reload and reset presets | Reload, and reset the separation, the presets and the budget to their loaded values |

The budget is the largest pop-out the loop allows for the nearest object, per eye, as a fraction of the eye image width. Raising it lets things come further out of the screen before convergence pulls in.

NvAPI bridge, exact NVIDIA semantics:

- `GetEyeSeparation` keeps returning 0.064.
- Separation percent = `separation / 0.064 × 100` (the game's magnitude), and the reverse for `SetSeparation`.
- `Get/SetConvergence` read and write `convergence` directly. The step functions use the hotkey steps.

`IStereoAPI` (the COM interface in `S3DAPI/StereoAPI.cpp`) keeps its signatures and switches to the new units. Its only callers passing these values are the two code-from-dump templates.

The OSD line becomes `Preset N | Sep 5.0% | Conv 12.5 (auto 8.30, budget 2.5%)` or `... | Conv 12.5 (focus 9.10)`, with separation shown as percent of screen width (negative on a preset with negative convergence, the sign it renders with) and convergences to three significant digits. Before the loop has published a value it reads `(auto, budget 2.5%)` or `(focus)`; a first start with no profile shows `Preset 1 | Sep 5.0% | Conv 10.0 (auto, budget 2.5%)`.

### Backend changes

**DX10/DX11.** The forward patch becomes `b = e`, `m41 = -e × c` with no projection scale. The selection logic that picks which P00 to multiply by (`camXScale`, the UI-focal test, the scaled-world case) is deleted from the forward path. Sites that need a camera position use `t = e × c / P00` from one resolver that merges the two existing P00 channels; when no P00 is known that frame, they skip the world-space edit and the forward shift still applies. The DX10 path calls the same helper and gains a convergence term. The modified-vertex-shader path is fed `{e, c, 0, zNear}`; the emitted shader code in `ShaderAnalysis` must be read first to confirm what it does with the second component.

**Vulkan.** The uniform block is written from the frame record: `sep = e_right`, `conv = c`, `eye = e_right × c / P00`, `wMin` unchanged. `Constants.cpp` reads the same record instead of reading the preset itself, so the shader path and the constants path cannot disagree. The clamp that turns negative convergence into zero is removed.

**DX9.** Every DX9 path moves to the clip-space pair by changing one place. In `UpdateProjectionMatrix`, the A and B terms are computed from the frame record:

```
A = e / DP11        B = -e × C / DP11
```

where DP11 is the x scale of whichever projection the driver chose and C is the convergence. Everything downstream (the stereo projection, `TransformBeforeViewport`, `CalculateFPMatrix`, the constants handed to the injected code) is unchanged code and produces:

| DX9 path | Result |
|---|---|
| Fixed-function draws | The game's projection gets `_31 += e`, `_41 -= e × C`: the clip-space matrix form exactly. |
| Vertex shaders, game projection known | `dp4` constants work out to `x += e × (w - C)`. |
| Vertex shaders, shader-only game | `dp4` constants are `{1, 0, e×C, e×(1-C)}` (to the seven digits of the synthetic projection's far plane), which is `x += e × (w - C × (w - z))`. See [The unit of convergence](#the-unit-of-convergence). |
| Patch method 2 | Constants `{e, C, 0, zNear}`, no squaring: `x += e × (w - C)` literally. |

Dividing by DP11 is what removes the FoV and aspect-ratio dependence the old A and B carried. The injected instructions themselves are not changed, so no shader is re-patched. The default patch method stays 0. Making method 2 the default would need each game's near plane and is left for the HelixMod work.

The per-shader convergence shift at `BaseStereoRenderer-inl.h:47-51, 109-113, 165-169` is replaced by computing that shader's constants from its own C.

**Legacy DX10 driver-interface path.** It is compiled into the DX10/11 DLL but its hooks are not installed while `UseCOMWrap` is 1, which is the shipped default. Its `UpdateProjectionMatrix` ([D3DDeviceWrapper.cpp:1421-1504](../S3DWrapper10/D3DDeviceWrapper.cpp#L1421-L1504)) is the same A and B code as DX9, so it takes the same change: A and B from the shared function. That is about a dozen lines and keeps it compiling when the preset fields change. It does not get depth readback, auto-convergence or the new crosshair, and its autofocus calls (`D3DDeviceWrapper.cpp:598, 742, 993`) are stubbed. Both sites get a comment saying the path has had the math change only, has not been run since COM-wrap became the default, and pointing at this document.

### Depth readback

Auto-convergence and the crosshair need the depth of what is on screen. Every backend gets a depth-buffer source built from the same four steps, and keeps the existing colour correlator as the fallback for frames where the depth buffer cannot be used.

1. **Find the scene's depth buffer.** The left eye's depth target at the presented size that took the scene's draws.
2. **Reduce it on the GPU.** A small shader writes, for each cell of a 64 × 36 grid, the nearest value in that cell as inverse distance (see below). Working in inverse distance makes the reduction a plain maximum whichever way the game's depth runs, and makes sky (inverse distance 0) harmless.
3. **Read the grid back** without stalling: one to three frames late, which the control loop is designed for.
4. **Statistics on the CPU** (`Shared/DepthSource.h`): a low percentile of the cells in the middle 85% × 90% of the displayed frame for "nearest", and a median of the centre cells for "aim depth". A cell that holds one stray near pixel is rejected by the percentile.

**Turning stored depth into distance.** For any perspective projection, inverse distance is a straight-line function of the stored depth value: `1/w = a + b × depth`. The shift in normalised device coordinates is `e × (1 - c/w)`, so it too is a straight-line function of stored depth. Only a and b are needed, after undoing the viewport's depth range:

| Case | a and b from | Projection needed |
|---|---|---|
| DX10, DX11, Vulkan, DX9 with a game projection | The projection's z row: depth = m22 + m23 / w, so `1/w = (depth - m22) / m23` | Yes, the z row only |
| DX9 shader-only | `C/w` is exactly `C × (1 - depth)`, from the formula the injected code applies | No |

**Per backend:**

| Backend | Depth access | Reduction and readback | Depth map | Known gaps |
|---|---|---|---|---|
| DX11 | Lift the scene-depth tracking and depth copy out of `FeatureHudSceneDepth` into the core so it runs for every game. | Compute shader to a 64 × 36 float texture, copy to a staging texture, map two frames later with do-not-wait. | `stereo::SceneZRow`, already recorded for every game. | Multisampled and typeless depth go through the feature's existing "any depth" path; confirm it holds for all games before relying on it. |
| DX9 | Create the wrapper's left depth surface as a sampleable depth texture (INTZ, else DF24 or RAWZ) when the game's depth surface is not multisampled. The format probe exists. | Pixel shader into a 64 × 36 float render target, then `GetRenderTargetData`, the same call the correlator already makes every frame (`BaseStereoRenderer_Utils.cpp:1679`). | Exact for shader-only games with no projection knowledge; z row of the game's projection otherwise. | Multisampled depth cannot be made sampleable on every vendor: fall back to the correlator. In symmetric eye mode the left depth buffer is displaced by its own disparity; apply the per-eye correction from `dynamic3d` §4.1 to the aim sample. |
| Vulkan | The layer sees every depth image at creation (`Resources.cpp:85`) and every pass's depth attachment (`CommandBuffer.cpp:516, 4374`). Add sampled usage at creation; pick the depth attachment of the presented-size passes with the most stereo draws. | Compute shader to a small host-visible buffer, read after that frame's fence. `AutoFocusVK.cpp` already does the same for colour. The reduction must be recorded at a point where the depth image's layout is known, which is the main new work. | z terms of the projection the constants path detects (`Constants.cpp:155` already tells infinite reversed-Z apart). | A game on the shader path with no detected projection has no depth scale. The compare operation gives the direction but not the near plane. Fall back to the correlator for those until a source is found. |
| DX10 | Add scene-depth tracking to `Device10Proxy`, mirroring DX11. | Pixel shader (no compute on 10.0), staging copy, deferred map. | z row of the matrix the DX10 path already patches. | Done last; DX10 has the fewest games. |

As built, DX10 got no depth readback (its depth assist uses the correlator only), and on DX9 the depth texture stands in for the game's own presented-size depth-stencil surface, created through the renderer's `CreateTexture` as a stereo pair, or as one wide texture under the wide render target. The wide target is double **height** with the left eye in the top half, not double width. See [What was built](#what-was-built).

Two things apply everywhere:

- **Mid-frame depth clears.** Many first-person games clear depth before drawing the weapon. The snapshot is taken at the point the scene ends (the first overlay draw, or the clear itself), not at present.
- **First-person weapons.** Where a weapon stays in the depth buffer it will be the nearest thing on screen. The percentile, the region of interest and the budget hotkeys are the controls for that; expect to tune the defaults against a first-person game on each backend.

Source order each frame: depth buffer, then correlator, then hold the last value. As built, a depth sample in which fewer cells than the percentile needs are nearer than the sky (an all-sky view included) is "nothing near" (0), which lets auto-convergence relax to the manual value; only a frame with no sample holds.

### Auto-convergence

One loop in `Shared/AutoConvergence.h`, following `dynamic3d` §4: a five-frame temporal median, an asymmetric EMA with a relative dead band, the closed-form target `c_target = z_near × (1 + 2 × budget / s)` capped at the manual value, smoothing in 1/convergence, and an approach-only snap on camera cuts. The budget comes from the per-game setting and the Alt+Num hotkeys.

The loop works in inverse distance throughout, so it takes the readback grid's values directly, in whatever convergence unit the backend uses.

When the depth buffer is unavailable it takes the correlator's value: disparity d of the centre strip in pixels gives `z = c / (1 - d / (s × W))` for a right-only eye mode. That is centre depth only, so in fallback the loop protects against what is in the middle of the screen.

The loop is disabled when separation or convergence is not positive, which covers the negative presets (seven, in six games; see the correction under [Profile corpus](#profile-corpus)).

It is the default mode for every preset that does not say otherwise.

As built, both loops take a floor from a depth-buffer sample: convergence does not come in past twice the game's near plane (`ConvergenceFloorFromNearPlane` of the near plane `NearPlaneInvW` reads off that sample's depth map; 2 on DX9's shader-only path). A correlator sample knows no near plane and sets no floor. A manual value already inside the floor is left alone.

### Autofocus

Autofocus stays as the alternative mode, with the behaviour it has today: the object at the centre of the screen keeps the depth it had when the mode was switched on. In the new model that means holding the ratio `convergence / z_aim` constant. On switch-on the loop records that ratio from the manual convergence and the current aim depth; each frame it sets `convergence = ratio × z_aim`, smoothed in 1/convergence. Changing convergence by hand while it is on re-records the ratio.

Differences from auto-convergence: it follows the centre of the screen and not the nearest object, it moves convergence in both directions, and the manual value is a starting point and not a ceiling.

Differences from today's autofocus: it writes the frame record and never the preset (finding 8), it takes aim depth from the depth readback with the correlator as fallback, and it shares the smoothing and hold-last-value rules with the crosshair. `ShiftSpeed` keeps setting how fast it follows. As built, `Max_ABS_rZPS` is no longer used (it is still read from old configs): the floor is the near-plane one described under [Auto-convergence](#auto-convergence), the same for both loops.

The correlator settings `SearchFrameSizeX/Y` and `FrameYCoordinate` stay for both modes.

### Crosshair

The laser sight is drawn into each eye's image before composition, at `dx = e × (1 - c / z_aim) × W / 2`. Drawing before composition makes it correct in every output mode, including the ones where today's post-composite draw cannot carry depth (interlaced, checkerboard, anaglyph, weave) and the paths that skip it entirely (Katanga, 3D Vision).

Aim depth is the centre median from the depth readback, with the `dynamic3d` §5.1 rules: EMA with a relative dead band, hold the last valid value when there is no sample, and start at the screen plane.

The HUD-at-scene-depth and sprite clamps move from "0.25 world units" to limits in eye-width fractions, wider in front of the screen than behind it (0.15 and 0.05 as starting values), branching on the sign of `1/z - 1/c` and not on the sign of the shift.

## What was built

The eight phases of the original roadmap were collapsed into one change on branch `stereo-controls-clip-space`. No live conversion of the legacy pair and no switch back to the old math were written; the stored form went straight to the clip-space pair, and the legacy fields are gone from `CameraPreset`. `StereoBase`, `One_div_ZPS`, `AutoFocusEnable`, `SeparationScale` and the global `ConvergenceShift` survive only in the profile reader, which converts them, and in the conversion functions of `Shared/StereoControls.h`.

An independent review round followed, with three reviewers: DX9, DX10/DX11, and Vulkan plus the core. None found a crash, a leak or a deadlock, and all three confirmed the math migration. The defects they found were in the depth-assist plumbing, and the fixes are part of what is described below: the near-plane floor and the sky rule, keeping the published value across preset switches, the DX9 depth-surface and correlator fixes, one owner for depth assist on DX10/DX11, and on Vulkan the laser sight under frame generation and the stricter refusal rules of the depth read.

### Shared headers (`Shared/`, header-only, pure math)

| File | What it holds |
|---|---|
| `StereoControls.h` | The `Controls` pair, `EyeSeparations` per eye mode, `ForwardShift`, `NdcShift`, `PixelShift`, `CameraOffset`, DX9's `Dx9AB` and `Dx9ShaderOnlyNdcShift`, the legacy conversions (`FromLegacy`, `FromLegacyDx9` for the test, `ConvergenceFromLegacy` for the reader), and `AssistedConvergence` (what a published depth-assist value renders as: for auto-convergence never above the manual value). |
| `DepthSource.h` | `DepthMap` (stored depth to inverse distance), `NearPlaneInvW` (the near plane read off a map), the 64 × 36 `DepthGrid`, `NearestInvW` (high percentile over a region of the displayed frame; 0, "nothing near", when too few cells are nearer than the sky, an all-sky view included), `AimInvW` (median of a patch at the aim point), `InvWFromDisparity` (the correlator's result as inverse distance), `EyeSampleOffset`. |
| `AutoConvergence.h` | `UpdateAutoConvergence` and `UpdateAutofocus` with explicit state; rates are per-60-Hz values converted with each frame's delta, so behaviour does not depend on frame rate. Both are disabled when separation or the manual convergence is not positive. Both take a floor, `ConvergenceFloorFromNearPlane` (twice the near plane), from depth-buffer samples only; a manual value inside it is left alone. `Max_ABS_rZPS` is not used. |
| `CrosshairPlacement.h` | `AimDepthState` (dead band, EMA, hold through sky and dropouts, screen plane until the first sample), per-eye overlay offsets and the asymmetric clamp (0.15 in front, 0.05 behind, per eye, as eye-width fractions). |

### Core (`S3DAPI/`)

- `GlobalData.h`: the constants (`DEFAULT_SEPARATION` 0.05, `MAX_SEPARATION` 0.25, `KEY_STEP_SEPARATION` 0.0025, `DEFAULT_CONVERGENCE` 10, `KEY_FACTOR_CONVERGENCE` 1.02, budget 0.025 in 0.005 to 0.10 by 0.0025), `DepthAssistMode`, `CameraPreset { Convergence, DepthAssist }`, `DataInput::Separation` (one magnitude per game) and `DataInput::AutoConvergenceBudget`, the built-in defaults (separation 0.05; presets 10 / 5 / 20 with auto-convergence; active preset 0), the load-time snapshot Ctrl+F5 restores (separation, presets, budget), `GlobalInfo::DepthAssistDepthBuffer`, and the hotkey table. `IsChanged`, which triggers the deferred save, compares all three presets, the separation and the budget. `Max_ABS_rZPS` is still read from old configs and no longer used. The hotkey names are the legacy ones (`StereoBaseIncrease`, `ZPSIncrease`, `ConvergenceShiftIncrease`, `ToggleAutoFocus`) so user remaps keep working; the Ctrl+Alt fine-shift entries are no-ops.
- `StereoFrame.h/.cpp`: `Snapshot` (the only place that applies the sign rule: the frame's separation is the game's magnitude with the sign of the active preset's convergence), `PublishAssistConvergence` / `AssistConvergence` (the value is keyed to the mode and the convergence's sign and dropped when they change; a preset switch, Ctrl+F5 or a profile reload keeps it; auto-convergence renders through `AssistedConvergence`; autofocus renders manual until the loop has published under the current manual value), the hotkey steps (`StepSeparation` on the magnitude, `StepConvergence`, `StepBudget`), `DerivedPresetConvergence` (half and double of the base, magnitude clamped, sign kept), the NvAPI bridge's units (`Nv*`: percent = separation / 0.064 × 100 on the game's magnitude; get-convergence returns the active preset's magnitude, set keeps a negative preset's sign), and `FormatOsdStatus`, which the DX9, DX10/11 and Vulkan OSD renderers all call and which shows the signed separation.
- `KeyboardHook.cpp`: Num ± steps the game's separation, Shift+Num ± the active preset's convergence, Num 7 / 8 / 9 select preset 0 / 1 / 2, Num / cycles the active preset's mode auto-convergence → autofocus → off, Alt+Num ± the budget, Ctrl+F5 restores the separation, the presets and the budget from the load-time snapshot (the depth-assist value is kept).
- `ReadData.cpp`: each `<Preset>` is recorded per layer (`ReadPresetLayer`) and applied element by element once every layer is read (`ApplyPresetLayers`), converting a legacy preset's convergence with `ConvergenceFromLegacy` (squared `One_div_ZPS` under `VertexShaderModificationMethod` 2) and skipping one whose `One_div_ZPS` is 0; then presets 1 and 2 take half / double of preset 0's convergence and its mode wherever no layer named them. The per-game `<Separation>` (read as a magnitude, clamped) and `<AutoConvergenceBudget>` (clamped) are read per layer; a layer whose legacy presets all have `StereoBase` 0 sets the separation to 0 unless it also has a `<Separation>`. A legacy global `<ConvergenceShift>` is logged once and ignored; `WriteInputData` removes it and writes `<Separation>`, `<AutoConvergenceBudget>` and all three presets in the new form. `<SeparationScale>` is read and ignored. `DepthAssistDepthBuffer` is an ordinary per-profile switch (default 1, in `Config.xml`).
- `StereoAPI.cpp`: `IStereoAPI` in the new units; `SetAutoFocus(false)` on an autofocus preset selects auto-convergence.
- `ImageProcessing.cpp`: the shared image-comparison worker (`ShiftFinder`) is woken by an event, not suspended and resumed. Its class is shared between `S3DAPI.dll` and the wrapper DLLs, so they must come from the same build.

### Backends

| Backend | Math | Depth source | Fallback | Crosshair |
|---|---|---|---|---|
| DX9 (and DX7/DX8 through it) | `UpdateProjectionMatrix` builds A and B with `Dx9AB` from the frame record; per-shader `ConvergenceShift` through `GetShaderConvergenceDelta` (`1 / (1/C + shift)`, clamped to `MAX_CONVERGENCE` on C's side). Shader-only games keep convergence in near-plane multiples. | `BaseStereoRenderer_DepthAssist.cpp`, `DepthGrid9.h`, `DepthAssist9.h`: a presented-size depth-stencil surface the game creates (or the auto one) is created as a sampleable depth texture (INTZ, DF24, DF16 or RAWZ) in its place, as a stereo pair or one wide texture (double height, left eye on top; no extra narrow per-eye twins for it). This is decided at creation from what cannot change while the game runs, not from whether depth assist is on. It is refused for multisampled depth, for formats with no sampleable stand-in, under `MonoDepthStencilTextures`, and under `DepthAssistDepthBuffer` 0. So turning depth assist or the laser sight on mid-game needs no restart, and nothing runs per frame while both are off. A game's `StretchRect` from a stand-in is redone as a depth-writing draw (depth only, stencil not copied); a copy into a stand-in from a plain surface fails with `D3DERR_INVALIDCALL`, as D3D9 would. The largest pass on it is reduced (ending at a depth clear, a switch of surface or Present, so before a weapon pass's clear) by `res/DepthGrid.psh` into a 64 × 36 R32F target, read back with `GetRenderTargetData` at a later Present once an event query has signalled. The depth map is the synthetic (near-plane-unit) one only on the shader-only path; `VertexShaderModificationMethod` 2 and `CheckOnlyProjectionMatrix` use their world-unit projection. Floor from the map's near plane. | The correlator (`ShiftFinder9`) when no depth sample has arrived for 0.25 s, at most 30 times a second; also while the laser sight is on and the legacy iZ3D `DX9LaserSight` has its asset loaded. On a device without `D3DCREATE_MULTITHREADED` it reads its strips back behind an event query, without blocking; where event queries are unavailable it is not auto-convergence's fallback. | `LaserSightRenderer9` drawn into each eye's image before composition, at the smoothed aim depth (each eye's view rect on the wide target). The legacy `DX9LaserSight` still draws as well when its `Driver/LaserSight.png` asset is present, which the current release does not ship. |
| DX11 | `StereoState.h`: right eye only, `x += e(w - c)` with no projection scale; camera offsets `t = e c / SceneP00()`, which prefers a feature value published this frame or the last, else the frame's voted camera; the camera-matrix tests prefer the vote (`CameraTestP00`). `ShaderConvergence` per shader (crossing zero clamps to `MAX_CONVERGENCE` on c's side, as DX9 does). The modified vertex shader's z-near variants no longer produce NaN. `StereoParams` texture (`FeatureStereoTexture`): zeros for the left eye, `(e, c)` of the bound vertex shader for the right. In-scene sprites keep the physical far bound (`SceneSpriteShiftBounds`); only HUD-at-scene-depth uses the overlay clamp on both sides. | `SceneDepth11.h`: the game's left, present-sized readable depth target that took the scene's draws, copied where the scene ends (`HudSceneDepth` reads the same copy), reduced by a compute shader to the 64 × 36 grid, mapped a few frames later without waiting. Map from `SceneZRow`, sky threshold from the value that buffer was cleared to (else its far end). One swap chain drives it (`Drive`) when a device has several. Refused for `DepthAssistDepthBuffer` 0, `DuplicateDraws` 0, feature level below 11_0, no z row; a source whose samples read nothing nearer than the sky hands over to the correlator. The switch does not stop a profile's HUD-at-scene-depth feature, which still takes its own depth copy. `DepthAssist.h`: one loop owns publishing per process (the last with a sample, kept until it goes 2 s without one while another has samples). | `ShiftFinder11` correlator on frames the depth buffer does not serve; its staging follows the back buffer's format (BGRA included; a format it cannot convert makes no copies). | `LaserSightRenderer` sprite drawn per eye by the composite pass (`SwapChain11Proxy::PlaceSight`). |
| DX10 | `Buffer10Proxy` and the RHW paths shift with `ShiftMatrix(e, c)`: DX10 has a convergence term for the first time. The legacy DX10 driver-interface path (`D3DDeviceWrapper.cpp`) uses `Dx9AB` and carries a comment that it has had the math change only. | None. | `ShiftFinderD3D10.h` correlator only, while depth assist is on, staging in the back buffer's format as on DX11. | None. |
| Vulkan | `StereoParams.cpp`: the right eye's block gets `sep = e`, `conv = c` (the depth-assist value when published, either sign), `eye = e c / P00`, P00 being the detected camera's or `VKSeparationScale` until one is found. `Constants.cpp` reads the same values. The stereo buffer is shared across queue families and written in the GPU timeline ahead of each graphics queue's first batch after a change; a settled auto-convergence publishes the same value and causes no write. | `DepthSourceVK.cpp` with `depth_reduce.comp`: the left depth attachment of the pass with the most stereo draws last frame (counting only draws after an in-pass clear), on a presented-aspect target at least a quarter of the swapchain wide, reduced by a compute dispatch at the end of that pass in the game's own command buffer, into a host-visible ring read after its fences signal. Sampled usage is added to depth images at creation, except external-memory, alias, sparse and protected ones. Needs the camera z row the constants path detects. Refused for layouts it cannot restore exactly, unstored attachments, shared depth, a graphics queue family without compute, `DepthAssistDepthBuffer` 0, and whenever the game's compute state could not be put back exactly (untracked binds, unknown dynamic offsets, too many push ranges, conditional rendering active); the maintenance6 bind and push commands are tracked. | `AutoFocusVK.cpp`: the correlator over strips copied from both eye images, only on the side-by-side composite and the SR weave, not under frame generation, for 8-bit, 10-bit and FP16 swapchains, once no depth sample has arrived for 30 presents. The loops run here per swapchain, once per frame the game drew (not again for generated frames). "Nearest" is taken over what the edge crop shows; the aim is read at the eye image's centre, `VKEdgeCrop` or not. | `LaserSightVK.cpp` with `LaserSightPlacement.h`: buffer-to-image copies into each eye before composition, on the composite, the weave, Katanga and 3D Vision paths. Under DLSS Frame Generation over Streamline it is drawn after generation over every presented image, real and generated, once into each squeezed half of the game's region (`Composite.cpp` `PresentOsdOnly`, and on the weave into each stretched half); compile-checked and unit-tested only. |

### Tests (`TestsPack/`, standalone, each built and run by its own `run.bat`)

| Test | Proves |
|---|---|
| `StereoControlsTest` | `StereoControls.h` against each backend's legacy math, written out again in double: forward shift, pixel shift, eye offset, DX9 A and B, negative `One_div_ZPS`, both DX9 branches. Fails on each of ten deliberately broken formulas. |
| `DepthSourceTest` | The depth map for real projections through real viewports, the DX9 shader-only map, the near plane read off a map, the grid statistics (sky as "nothing near"), the correlator inversion. |
| `AutoConvergenceTest` | Both loops and the aim depth on replayed sequences at several frame rates: the pop-out settles on the budget, the manual value is never exceeded, the floor holds, approach cuts snap, recessions ease, no thrash near the camera, dropouts hold, frame-rate independence. |
| `Dx9StereoPathTest` | The DX9 stereo paths (projection, fixed function, the shader constants, per-shader convergence) and the DX9 depth assist (depth map per driver projection, the reduction texel by texel, the correlator conversion, the sight's placement). |
| `Dx11StereoPathTest` | The DX10/DX11 per-site formulas against the model, the inverse patch, and the DX11 depth assist (depth map, reduction, correlator, sight offsets, overlay and sprite clamp bounds). |
| `VkStereoPathTest` | The Vulkan stereo block, the constants path's right projection and patches, the fragment and compute patches, the depth map and reduction, the correlator's sign and width, the sight offsets, and the sight's placement in the frame-generation pictures (`LaserSightPlacement.h`). |

`StereoMatrixTest` (existing, for `Shared/StereoMatrix.h`) is run alongside them. None of them is in CI.

### Tests and build

Recorded on 2026-12-09, after the review fixes:

- All seven standalone tests pass: `StereoControlsTest` 15,334 checks, `StereoMatrixTest` 444, `DepthSourceTest` 4,378, `AutoConvergenceTest` 1,251, `Dx9StereoPathTest` 239,256, `Dx11StereoPathTest` 68,911, `VkStereoPathTest` 19,386.
- The full `S3DDriver.sln` builds in Final Release on x64 and Win32 with the v143 toolset, except six (x64) and seven (Win32) old boost-based test projects. Those fail to link identically on the base commit, because the checked-in boost library targets v145; they are not part of this change.
- `wiz3D-proxy.sln` and `NvDirectMode.sln` build on both platforms.
- `S3DAPI.dll` and the wrapper DLLs must come from the same build: the image-comparison worker's class (`ShiftFinder`, now woken by an event) is shared between them.
- The Vulkan laser sight under DLSS Frame Generation is compile-checked and unit-tested only. It needs an RTX 40-series or newer GPU and a Streamline game, and could not be run here.

### Profile conversion

`tools/convert_stereo_presets.py` converted `BaseProfile.xml` as text (the file is not well-formed for a strict parser and must otherwise come back byte for byte), honouring `<Engine>` blocks, skipping presets inside comments, and completing partial presets from the legacy `Config.xml` defaults. `--check` reports without writing and exits 1 while live legacy presets remain. It converted 205 presets in 195 containers; the special cases are listed in the correction under [Profile corpus](#profile-corpus). It adds a per-game `<Separation Value="0"/>` where every legacy preset in a container has `StereoBase` 0 (Brothers in Arms Road to Hill 30, Sims 2 EP1) and removes `<SeparationScale>`. `Config.xml`'s `DefaultProfile` now defines `<Separation Value="0.05"/>`, `<AutoConvergenceBudget Value="0.025"/>` and only preset 0 (convergence 10, auto-convergence).

### Documentation

The user-facing pages describe the new controls and carry the notes a release needs (stronger default depth, auto-convergence on by default and how to turn it off, Num / cycling three modes, convergence no longer reducing depth, Alt+Num adjusting the budget, per-game separation reset, weapons and UI taking the scene's separation, DX10 gaining convergence, a downgrade losing tuning saved by this build, the DX9 depth-surface substitution and its off switch, the laser sight under frame generation): `wiki/Hotkeys.md`, `wiki/Profiles.md`, `wiki/Troubleshooting.md`, `wiki/API-Vulkan.md`, `wiki/API-DirectX-10.md`, `wiki/Injector-3D-Vision-Automatic-Aware.md`, the README's hotkey table and `release-readme.txt`. The `Config.xml` comments describe each element.

## Testing checklist

Nothing below has been done. Each item names what to look at and how to tell which depth source is in use.

### Which depth source is active

- **DX9**: set `CollectDebugInformation` to 1 and read `wiz3D_Logs\wiz3D_proxy.log` next to the game. It gets `[wiz3D] DX9 depth assist status: ...` every 5 seconds while depth assist is needed (the source, the depth map, the nearest and aim distances, the target, applied and manual convergence, the sample rate, the separation and the budget) and the state lines below; without the setting the state lines go to the debugger output only (DebugView), and the two `StretchRect` lines to the log as well. On every change of mode, source, depth-buffer state or correlator availability the wrapper prints `[wiz3D] DX9 depth assist: <auto-convergence|autofocus|off>, source <depth buffer|correlator|none>, depth buffer: <state>`, with `, correlator: off (no event queries on a device without D3DCREATE_MULTITHREADED: reading its strips back would stall the GPU)` appended where that applies; or `[wiz3D] DX9 depth assist: idle (off, or stereo off)`. The state says why the depth buffer is not read: `switched off`, `multisampled`, `mono depth textures`, `no sampleable format`, `stand-in not stereo`, `no presented-size depth surface`, `no scene pass on it`, `no depth map for the pass`, `resources failed`; `reading` when it is. Two lines appear at most once each when the game copies depth with `StretchRect`: `[wiz3D] DX9 depth assist: the game copies depth (StretchRect) from a depth surface made sampleable for depth assist; done as a depth-writing draw (depth only, stencil not copied).` and `[wiz3D] DX9 depth assist: the game copies depth (StretchRect) into a depth surface made sampleable for depth assist, which D3D9 cannot do, so that copy fails; if the game then shows missing or wrong occlusion, set DepthAssistDepthBuffer=0 in its profile.` Release (not Final Release) builds also show the source, depth map, nearest and aim depths and the target and applied convergence on the debug info page (Ctrl + Num *).
- **DX11 and DX10**: set `CollectDebugInformation` to 1. `wiz3D_Logs\wiz3D_proxy.log` next to the game then gets, every 60 frames and whenever the source changes, `depth assist (<mode>, loop <p>, publishes|another loop publishes): source <depth buffer|correlator|none>; depth buffer: <why> | last sample from ...: nearest ..., aim ... (distance, 0 = none) | sight ... | target ..., applied ... (manual ..., floor ..., separation ...)`. A change of owner logs `depth assist: loop <p> publishes the convergence now (previous owner <p>)`, and on DX11 `SceneDepth: swap chain <p> reads the scene depth now (...)` names the swap chain that reads depth. Every 300 frames DX11 also logs `SceneDepth frame N: copy at <a depth clear | a depth-overwriting draw | the first overlay draw | the frame's end | a profile feature>, after D draws into the scene depth ... | depth clears and overwriting draws ...`, `depth grid (...)` with a 16 x 9 character picture of the read-back grid (`.` sky, digits 0 to 7 for distance under 20, 40, 80 and doubling) and the centre cells, and `laser sight: left eye at ..., right eye at ...` with the aim distance. On DX10 the reason is always that DX10 has no scene-depth readback.
- **Vulkan**: `wiz3D_Logs\S3DWrapperVK.log` always gets `[depth] active: ... mapped by <the detected projection | calibration from both eyes' depth ...>` or `[depth] idle: <reason>` when the depth source's state changes; on a game with no detected projection `[depth] calibration started ...`, then `[depth] calibrated (frame N): invW = a +b * depth, <pinned|free> fit, ... near plane ..., ...` once the map is trusted, `[depth] calibration lost ...` if it stops explaining the rows, and `[depth] cannot calibrate: <the separation is 0 | the convergence is not positive>`; `[depth] reading <w>x<h> ...` when a depth image is first reduced, `[depth] frame N: scene depth ...` when the chosen depth image changes, `[depth] depth source unavailable (...)` if it cannot be built, and `[assist] correlator ready ...` or `[assist] swapchain format ... has no correlator reader`. With `CollectDebugInformation=1`: every 600 frames `[depth N] recorded ..., read ..., void ..., ring full ..., no map ...; scene depth ... (best pass ... draws), last refusal: <reason>; map: <projection row | calibrated (...) | none yet (...)>; calibration frames ..., accepted ..., void ..., last not accepted: <reason>`, and once a second while a mode or the laser sight is on `[assist] source=<depth (projection row)|depth (calibrated map)|colour|none> nearest invW=... aim invW=... | mode=... target=... applied=... manual=... rendering=... floor=... sep=... budget=...`.

### Per backend, in at least one first-person and one third-person game

1. **Defaults.** First start without a `UserProfile.xml`, in a game with no profile: the OSD reads `Preset 1 | Sep 5.0% | Conv 10.0 (auto, budget 2.5%)`, and `(auto ..., budget 2.5%)` once a sample arrives. Num 7 / 8 / 9 show `Conv 10.0` / `5.00` / `20.0` and the separation does not change. In a game whose base profile tunes preset 0, the game starts on that value and Num 8 / 9 show half and double of it. In a game with a negative convergence (Portal 2, Freelancer) the OSD shows a negative `Sep`. With an older `wiz3D_Config.xml` that defines three presets, Num 8 / 9 show 10 (expected).
2. **Separation.** Num ± moves the far background's disparity by 0.25% of the screen width per press, the value carries across Num 7 / 8 / 9, and zooming (a scope, a FoV slider) leaves it unchanged.
3. **Convergence.** With depth assist off (Num / twice), Shift+Num ± moves the screen plane by 2% per press; the far background's disparity stays the same.
4. **Signs.** A near object shows crossed disparity (its right-eye image left of its left-eye image). With the laser sight on, aim it at a far surface and then at a near one: its disparity must change in the same direction as the world's, and it must sit on the surface under it, not float in front of or sink behind it, in side-by-side, interlaced and weave output.
5. **Auto-convergence.** Walk up to a wall: the OSD's `auto` value falls and the wall stops at the budget's pop-out; back away and it eases back, never past the manual value. Look at open sky only: it relaxes to the manual value. Press against a wall with a depth-buffer source: the `auto` value stops at the floor the debug line shows (twice the near plane; 2 on a DX9 shader-only game). Alt+Num ± changes how far things come out. A camera cut to a close-up snaps; a cut away eases. Switching presets or pressing Ctrl+F5 with auto-convergence active must not flash one frame at the manual value.
6. **Autofocus.** Switch it on looking at an object: the object keeps its depth while the camera approaches and recedes; Shift+Num ± re-records it, and the frame after the key press shows the new manual value, not the old assisted one.
7. **First-person weapon.** Check that the weapon does not hold auto-convergence permanently close (the `auto` value stays near the weapon's distance whatever the scene). If it does, find whether the game clears depth before the weapon; with `CollectDebugInformation` on, DX11 logs `SceneDepth: scene depth <w>x<h> ...` for the target it copies, and Vulkan's `[depth] frame N: scene depth ...` names the chosen image and pass. Weapons, 3D menus and UI with their own projection now take the scene's separation; check they look acceptable and note games that need a per-shader `Multiplier`.
8. **Fallback.** Set `DepthAssistDepthBuffer` to 0 in the game's profile: the source must become the correlator (DX9 `correlator` with `switched off`; DX11 `correlator`; Vulkan `colour`) and depth assist must still work for what is at the centre of the screen.
9. **Two swap chains (DX11).** In a game with a launcher, a video or a second window, the log must show one loop publishing and one swap chain reading depth.

### DX9 depth-surface substitution

Run several DX9 games (at least one with MSAA, one with shadows read from depth, one with a post-process that samples depth, and one that copies depth with `StretchRect`) with the default settings and confirm nothing renders differently from a run with `<DepthAssistDepthBuffer Value="0"/>` in the game's profile. That switch is read before the device exists, so restart the game after changing it. Watch DebugView for the two `StretchRect` lines above; a copy into a stand-in is the case that can break occlusion. With all presets' depth assist and the laser sight off, check the frame rate is unchanged, then switch depth assist on mid-game: the source must become `depth buffer` without a restart. On a game created without `D3DCREATE_MULTITHREADED`, check that the correlator does not stall frames, and whether the `correlator: off` suffix appears.

### Vulkan laser sight under DLSS Frame Generation

Needs an RTX 40-series or newer GPU and a game that uses frame generation through Streamline; check both the side-by-side output and the SR weave. Look for:

- ghosting or smearing of the sight (it must be drawn after generation, so it is never interpolated);
- a doubled sight, or a sight in one eye only, or at screen depth while the world under it is not;
- the sight off-centre in a letterboxed game (it must be centred in the game's region of each half);
- the sight missing on generated frames, which shows as flicker at half the presented rate;
- a wrong depth compared with the same scene with frame generation off;
- in the log, `[assist]` lines and depth-assist steps once per real frame, not once per presented frame.

### Old `UserProfile.xml`

Copy in a file saved by an older build (legacy `StereoBase`, `One_div_ZPS`, `AutoFocusEnable`, a global `ConvergenceShift`, `Presets Active`). Check: each preset's convergence is `1 / One_div_ZPS` (squared `One_div_ZPS` under `VertexShaderModificationMethod` 2); none of the three is half or double of another unless the old values were; the separation is 5% (0 if every old preset had `StereoBase` 0), negative in the OSD on a preset with negative convergence; `AutoFocusEnable` 1 gives autofocus, 0 auto-convergence; the active preset is kept; after any hotkey change and five seconds the game's entry holds `<Separation>`, `<AutoConvergenceBudget>` and three presets of `<Convergence>` and `<DepthAssist>`, and no `StereoBase`, `One_div_ZPS`, `AutoFocusEnable`, `SeparationScale` or `ConvergenceShift`. Then edit a value by hand and press Ctrl+F5: the edit must take effect and survive a restart.

### NvAPI bridge

In a 3D-Vision-aware game with in-game sliders (DX9 and DX11): the game's separation of 100% gives 6.4% in the OSD, and its convergence appears unchanged as `Conv` (the bridge reports its magnitude; setting it on a negative preset keeps the preset negative).

## Risks

| Risk | Mitigation |
|---|---|
| 5% separation with a legacy convergence value gives about six times the pop-out those presets were tuned for | Auto-convergence is on by default and bounds it. The two landed together. |
| A first-person weapon holds auto-convergence permanently close | Snapshot depth before a mid-frame clear; tune percentile and region; budget hotkeys |
| Vulkan depth layout tracking is harder than expected | The depth read refuses whenever it cannot restore the game's state exactly, and the correlator fallback keeps auto-convergence working; the log names the last refusal |
| A depth buffer is picked that is not the scene (shadow map, reflection, post-process) | Presented-size and draw-count tests, as the DX11 feature already does. No debug overlay was built; the debug lines (see [Testing checklist](#testing-checklist)) name the source and, on DX11 and Vulkan, the chosen target |
| DX9 depth-texture substitution breaks a game, now in every DX9 game with an eligible depth surface whatever the mode | Per-profile off switch `DepthAssistDepthBuffer` (also honoured by DX11 and Vulkan); `StretchRect` from a stand-in is emulated; a copy into one fails and says so once in DebugView; correlator fallback |
| The Vulkan laser sight under frame generation has never run | Placement is pure math covered by `VkStereoPathTest`; the [checklist](#vulkan-laser-sight-under-dlss-frame-generation) lists what to look for |
| Weapon and UI depth changes look like regressions | They are the intended NVIDIA-style behaviour; `VKViewModel` keys and per-shader `Multiplier` remain for per-game trims; call it out in notes |
| A world-space edit is skipped because no P00 is known that frame | Forward shift still applies; this is the same condition under which those features already fall back today |
| The modified-vertex-shader path emits something other than what the constants imply | Read `ShaderAnalysis` emission before touching it; keep it on the old constants until confirmed |
| The four profiles whose legacy separation was extreme relied on it for a reason not visible in the file | They were on the conversion script's special-case list; none has been looked at in a game |
| Mixed DLLs from different builds | `S3DAPI.dll` and the wrapper DLLs share the image-comparison worker's class and must be from the same build |

## Decisions

Made by the owner on 2026-12-06 unless dated otherwise.

1. **Legacy presets are converted statically.** No runtime latch and no attempt to preserve tuned depth strength.
2. **Default separation is 5%** from the release that switches the stored form.
3. **The legacy DX10 driver-interface path is left alone**, with comments for whoever picks it up.
4. **All of DX9 moves to the clip-space pair now.** HelixMod support is not part of this work.
5. **The freed Alt+Num keys adjust the auto-convergence budget.**
6. **ControlCenter is left alone.**
7. **Depth readback is built for every backend** so auto-convergence is universal. (As built, DX10 has the correlator only; see [Still open](#still-open).)
8. **Auto-convergence is on by default** (2026-12-09).
9. **Autofocus is kept** as an alternative mode to auto-convergence (2026-12-09).
10. **The presets are convergence presets; separation is one value per game** (2026-12-09). Num 7 / 8 / 9 select three convergences, each with its own depth-assist mode; Num ± changes the game's separation whichever preset is active, and a preset with negative convergence renders it with the sign flipped.
11. **Presets default to tuned / half / double, and games start on the tuned one** (2026-12-09). Preset 0 is the game's tuned convergence (10 without a profile); presets 1 and 2 default at load to half and double of it, with its mode, unless a layer sets them; the default active preset is 0.

Three choices were made while applying these and are easy to reverse:

- Under decision 1, legacy separation is reset to the default instead of being converted with an assumed field of view. The reasoning and the numbers are under [Converting legacy presets](#converting-legacy-presets).
- Under decision 3, "left alone" is read as: no new features and no testing, but the path does take the A and B change, because it is the same dozen lines as DX9 and is less code than a shim that would otherwise be needed to keep it compiling. The owner asked on 2026-12-09 whether patching it was simple; it is.
- Under decision 4, DX9 keeps the existing injected instructions and patch method 0, which leaves convergence in near-plane multiples for shader-only games. The reasoning is under [The unit of convergence](#the-unit-of-convergence).

## Still open

1. **Run in three games so far (2026-12-10); the rest of the [Testing checklist](#testing-checklist) is open.** Vulkan: Longshot (an emulator, profile `Lichii`, the shader path), where separation, convergence and auto-convergence from the calibrated depth buffer work, after the two fixes in items 4 and 5. DX9: Mini Ninjas (the shader-only path), where auto-convergence runs from the game's depth buffer at about 26 samples a second and its log shows the target at 1.5 times the nearest distance, as the budget and separation in use give; autofocus follows the aim distance both ways. The laser sight draws at the aim depth in both games; on DX9 it had never drawn (its crosshair texture was not lockable), fixed the same day. Autofocus also works in Longshot. DX11: BioShock Infinite (32-bit, UE3), where auto-convergence, autofocus and the laser sight read the scene's depth after the fix in item 7. Autofocus keeps the ratio it had when switched on, so switched on while looking thousands of units away it sits at the convergence floor for anything nearer. Not yet run: DX10, a second DX11 game, a DX9 game on the game-projection path, a Vulkan game on the constants path, and the laser sight under DLSS Frame Generation.
2. **The Vulkan laser sight under DLSS Frame Generation is untested at run time.** It needs an RTX 40-series or newer GPU and a Streamline game; see [the checklist](#vulkan-laser-sight-under-dlss-frame-generation).
3. **Vulkan, work on another queue family.** The stereo buffer is written in each graphics queue's timeline; async-compute work reads what a graphics queue last wrote, unordered with that write, so while convergence is moving it can see the previous frame's values for one frame.
4. **Vulkan games with no detected camera projection** (the shader path: the emulator profiles) get their depth scale by calibration: `S3DWrapperVK/DepthCalibration.h` matches rows of the left and right depth buffers, whose disparity is a straight-line function of the stored depth, and fits `invW = a + b * depth` with no knowledge of the projection. This was added on 2026-12-10 after the first game test (Longshot, profile `Lichii`) showed the depth source never started on such games. It reproduces a known projection within 0.3% on a test scene for D32F, D24S8 and D16, standard and reversed, single-sampled and MSAA, and in Longshot it calibrated within a few frames of 3D starting (`invW = 10 - 10 * depth`, near plane 0.1). It stays uncalibrated, with the correlator as the source, on scenes with too little depth variation, with non-linear depth (`gl_FragDepth`, logarithmic depth), or while separation is 0. A wrong viewport width for the clip shift, or a `VKViewModel` weapon filling most of the frame, could mis-scale it. The correlator still runs only on the side-by-side composite and the SR weave (not under frame generation, and not on the Katanga or 3D Vision paths) and only for 8-bit, 10-bit and FP16 swapchains.
5. **Vulkan, when the stereo values may change within a frame.** A frame draws the right eye's geometry into a depth buffer more than once (a depth prepass, then the pass that tests against it), so a convergence that changes between the two makes near geometry fail the depth test: in the Longshot test (2026-12-10) the right eye flashed sky-coloured patches while auto-convergence moved. Convergence itself was correct; the change landed mid-frame, because the emulator presents from another thread. The values now change only ahead of a submit that `S3DWrapperVK/FrameStarts.h` has proven to be a frame start: one that clears a depth buffer whole, where the frames before showed that nothing drawn after that clear tests against depth drawn before it. Of the proven clears, only one whose depth buffer holds at least half the draws of the largest proven one counts (the scene's depth, not a small target cleared beside it), and not in a submit that itself draws on depth begun since that buffer's previous clear: the emulator reuses depth images in new roles, so a buffer proven while it was cleared at the frame's start can be cleared mid-frame a scene later (the second game test still showed occasional near-fullscreen flashes, which this is the likely cause of). Until a start is proven the values keep still (up to 24 presents at first, 240 once one has been proven), then the older rule applies (a submit that clears the depth buffer with the most stereo draws). A first version used only that older rule and still flashed in the game. The proof is checked in `TestsPack\VkStereoPathTest` and on a test scene (a second depth buffer cleared between the prepass and the tested pass: 342 of 400 frames defective under the older rule, 0 with the proof); in the game a session of several thousand changes then showed none splitting a scene depth buffer and no flashes. Limits: a game that draws the previous frame's tail and clears the next frame's depth in one submit has no provable start and keeps the older rule; a depth buffer the game never clears whole is not counted. `S3DWrapperVK.log` reports the rule in force as it changes (`[stereo] frame starts proven ...`; the first 6 changes, 48 with `CollectDebugInformation=1`), and with that setting a `[stereo N] value changes ...` line every 300 presents (with `depth buffers split by a change`, which should stay 0) a few `[stereo trace N]` runs listing each submit's depth clears and draws, and up to 16 `[stereo split N]` lines for changes counted as splitting a depth buffer, naming the submit each went ahead of (a single draw on a small buffer the game refills without clearing is counted too, and is harmless).
6. **DX10 has the correlator only and no laser sight.** Depth readback for DX10 (a pixel-shader reduction, since 10.0 has no compute) was planned and not built.
7. **DX11, a depth buffer wiped by a draw.** A first-person game clears its depth ahead of the weapon, and the scene's depth is copied just before that clear. BioShock Infinite (UE3) makes that clear with a full-view quad whose depth test passes everything, not with `ClearDepthStencilView`, so the copy was taken at the scene's end and held only the weapon: the aim reading was empty in 290 of 314 samples, and autofocus and the laser sight had no depth. Such a quad (at most 6 vertices, depth written, comparison ALWAYS, a viewport of at least 80% of the presented size) after 100 draws into the scene's depth now takes the copy as a clear call does; the clear-call, first-overlay and end-of-frame copy points are unchanged. In the game the aim reading then had a value in 214 of 216 samples. The weapon is still in that copy (the game draws it once before the wipe too), so auto-convergence still counts it as the nearest object. A game that draws such a quad mid-scene for another reason gets its copy early, with part of the scene.
8. **DX11 falls back to the correlator** on devices below feature level 11_0 (no compute for the reduction), in record/replay mode (`DuplicateDraws` 0), which tracks no depth target, and on frames with no scene projection z row.
9. **DX11 with two swap chains of different sizes.** The presented size the depth tracker compares targets with is set by whichever swap chain last set up its back buffers (`Device11Proxy::SetPresentSize`) and has no owner, so the scene's depth target can be judged the wrong size and depth assist fall back to the correlator.
10. **The standalone tests are not in CI.** The only workflows are the nightly and release publishers, where a test step could block a release.
11. **An older installed `wiz3D_Config.xml` with three presets** in its `DefaultProfile` gives tuned / 10 / 10 instead of tuned / half / double, because those slots count as set. The user pages say how to fix it.
12. **`S3DWrapper9/compile_shaders.bat`** begins by deleting every generated shader header (`del Shaders\*.h`), so a run that stops part-way (no `fxc.exe` on the path, one shader failing) leaves generated headers the DX9 wrapper includes missing.

# Hotkeys

Default bindings as of **0.4.3**. Every key can be remapped by editing the `<Hotkey>` entries at the top of `BaseProfile.xml` — the names in the "Binding" column below are the XML names to use.

## Stereo tuning

| Keys | Action | Binding name |
|---|---|---|
| **Numpad +** / **Numpad -** | Separation ± 0.25% of the screen width (range 0 to 25%), one value for the game whichever preset is active | `StereoBaseIncrease` / `…Decrease` |
| **Shift + Numpad +** / **-** | The active preset's convergence × / ÷ 1.02: the screen plane moves further away / closer | `ZPSIncrease` / `…Decrease` |
| **Alt + Numpad +** / **-** | Auto-convergence budget ± 0.25% (range 0.5% to 10%) | `ConvergenceShiftIncrease` / `…Decrease` |
| **Numpad \*** | Toggle stereo on / off | `ToggleStereo` |
| **Numpad /** | Cycle depth assist on the active preset: auto-convergence → autofocus → off | `ToggleAutoFocus` |
| **Ctrl + Numpad /** | Toggle the laser sight | `ToggleLaserSight` |

Holding a key repeats it, in larger steps the longer it is held. **Ctrl + Alt + Numpad +** / **-** (the old fine convergence-shift keys) no longer do anything. The binding names are the old ones, so existing key remaps keep working.

### What the numbers mean

The status strip (**Ctrl + F1**) shows the active values, for example `Preset 1 | Sep 5.0% | Conv 12.5 (auto 8.30, budget 2.5%)`.

- **Separation** (`Sep`) is the depth strength: how far apart the two eyes' images of something at infinity (sky, horizon) are, as a percentage of the screen width. The default is 5%. It is one value per game, kept when you switch presets. It does not change with the game's field of view (zooming a scope leaves the background where it was) or with convergence. In the few games whose profile needs a negative convergence, the separation is applied the other way round too, and the status strip shows it as a negative percentage.
- **Convergence** (`Conv`) is the distance of the screen plane, one per preset. Anything closer than it comes out of the screen, anything further sits behind it. Changing it moves things in front of or behind the screen; it does not change how deep the background is. The unit is the game's own world units, so the numbers differ from game to game. DX9 games that draw everything through vertex shaders count it in multiples of the game's near plane instead.
- **Depth assist** adjusts the convergence the game is drawn with while you play, per preset:
  - **Auto-convergence** (the default, `auto`): when the nearest thing on screen would pop out further than the budget, it pulls the screen plane in. Your convergence is the ceiling: it only ever brings the screen plane closer than what you set, and when nothing is near (only sky in view) it eases back to your value. In `Conv 12.5 (auto 8.30, …)`, 12.5 is your convergence and 8.30 the one in use.
  - **Autofocus** (`focus`): keeps whatever is at the centre of the screen at the depth it had when you switched autofocus on. It moves the screen plane both ways, starting from your convergence.
  - **Off**: your convergence, as set.

  Neither mode saves what it computes. Only your own convergence is stored, and switching the mode off returns to it. Both read the game's depth buffer where they can, and then do not pull the screen plane in past twice the game's near plane (a value you set closer than that is left alone); where they cannot, they compare the left and right images at the centre of the screen, so they only see what is in the middle. To turn auto-convergence off, press **Numpad /** twice (auto-convergence → autofocus → off). The mode is saved with the preset.
- **Auto-convergence budget** (`budget`) is how far the nearest object may pop out of the screen, per eye, as a percentage of one eye's image width, before auto-convergence pulls the screen plane in. The default is 2.5%. Raise it for more pop-out; lower it if close objects are uncomfortable. Like separation, it is one value per game.
- **Laser sight**: a crosshair at the centre of the screen, placed at the depth of the surface under it (at the screen plane until the first depth reading). It is drawn into each eye's image before the output mode combines them, so it keeps its depth in every output mode. It is not available on DX10.

## Presets

Three per-game convergence presets. Each stores its own convergence and depth-assist mode; separation and the auto-convergence budget are one value for the game and stay as they are when you switch.

| Keys | Action |
|---|---|
| **Numpad 7** | Select Preset 1, the base: the game's tuned convergence, or 10 for a game without a profile. Active at first start. |
| **Numpad 8** | Select Preset 2: half the base convergence (the screen plane closer) |
| **Numpad 9** | Select Preset 3: double the base convergence (the screen plane further away) |

Presets 2 and 3 take the base's depth-assist mode (auto-convergence unless the profile says otherwise). A game's profile can set any of them itself. Half and double are worked out once, when the profile loads: tuning Preset 1 later does not move the other two, and once your `UserProfile.xml` is saved it holds all three as they are. A game you have played before starts on the preset you last used.

## OSD and info

| Keys | Action |
|---|---|
| **Ctrl + F1** | Toggle OSD (status strip + FPS) |
| **Shift + F1** | Toggle hotkey-help overlay |
| **Shift + Numpad \*** | Toggle wizard overlay |

## ShaderHunter (per-game fix discovery)

ShaderHunter is an in-game CRC-browse mode. Enter it, cycle shaders, see what each one draws, mark the ones you want fixed.

| Keys | Action |
|---|---|
| **Ctrl + Numpad 0** | Enter / exit ShaderHunter |
| **Numpad 1** / **Numpad 2** | Previous / next CRC (or previous / next draw in Draw-granularity mode) |
| **Numpad 3** | Capture current CRC to `wiz3D_Logs/Shaders/Hunter/` |
| **Numpad 4** | Force current CRC to mono **and persist it to UserProfile.xml** |
| **Numpad 5** | Toggle hunt granularity (CRC-level ↔ Draw-level within a CRC) |

See [ShaderFixes](ShaderFixes) and [ShaderHunter](ShaderHunter) for the full workflow.

## Profile reload

| Keys | Action |
|---|---|
| **Ctrl + F5** | Re-read `BaseProfile.xml` + `UserProfile.xml` from disk |

**What Ctrl+F5 actually does**: it throws away your in-memory separation, presets (convergence, depth-assist mode) and auto-convergence budget and restores them from the snapshot captured when the profile was last loaded. Depth assist carries on from where it was. Then it re-parses `BaseProfile.xml` + `UserProfile.xml` from disk so any text-editor changes to those files take effect live.

This means **any adjustment you made with the hotkeys above that hasn't been written to `UserProfile.xml` is discarded**. Separation, convergence, the depth-assist mode and the budget all auto-write — a deferred `WriteInputData` fires ~5 seconds after you stop tuning. So if you've been nudging comfort while in-game, waiting a beat before you hit Ctrl+F5 keeps the value.

## Debug / dev-only (NOT in release builds)

These are compiled out of the shipping `Final Release` build but may appear if you're running a `Release` CI smoke build:

- **Numpad 1 / 2 / 3** when not in ShaderHunter — ZNear / Multiplier / page-switch (dev).

## Screenshot

| Keys | Action |
|---|---|
| **Ctrl + F12** | Save stereo screenshot to the install's `wiz3D_Logs/Screenshots/`. Moved off PrtScn in 0.4.3 (issue #49) so Steam / Windows Shift+S / Afterburner don't fight us for the key. |

## Hotkey OSD

In-game, press **Shift + F1** to see a condensed version of the above overlaid on the screen.

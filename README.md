# HaqEngine

Frame generation for the Steam Deck, written in Rust as a Vulkan layer. HaqEngine sits between a game and the screen, estimates motion between two real frames on the GPU, and shows one to three generated frames in between, so a game capped at 30 fps can be displayed at 60 or 90.

It is tuned for the Deck's GPU: the default Battery mode costs about 2 ms of GPU time per real frame at 1280×800 and needs no data from the game (no motion vectors, no depth).

## Status

Version 0.2.5, experimental. Tested on the Steam Deck OLED (RADV VANGOGH) in SteamOS gaming mode with Wuthering Waves, Monster Hunter Wilds and Arknights: Endfield through Proton. Other Vulkan games, including DirectX games running through DXVK or vkd3d-proton, should work but are untested.

## Install

### With HaqGen

[HaqGen](https://github.com/Enotherms/HaqGen) 0.1.5 or newer installs HaqEngine from its Quick Access panel: press **Install HaqEngine** in the **Engine (experimental)** row. HaqGen downloads the release it is pinned to, checks its checksum and installs it, and offers **Update HaqEngine** when it ships a newer version. Then choose **HaqEngine** per game; HaqGen sets the launch variables below for you.

<img src="assets/haqgen-engine.png" width="260" alt="HaqGen's Engine row with HaqEngine selected, its options and the FPS cap">

### By hand

On the Deck, in desktop mode or over SSH:

```sh
tar -xzf haqengine-0.2.5-x86_64-linux.tar.gz
sh haqengine-0.2.5-x86_64-linux/install.sh
```

This copies `libhaqengine.so` to `~/.local/lib` and writes the layer manifest to `~/.local/share/vulkan/implicit_layer.d/haqengine.json`. Nothing outside your home folder is touched. `uninstall.sh` removes both files.

The layer stays inactive until a game is started with `HAQENGINE=1`.

## Use

Set the game's Steam launch options:

```
ENABLE_GAMESCOPE_WSI=0 HAQENGINE=1 HAQENGINE_MULTIPLIER=2 %command%
```

`ENABLE_GAMESCOPE_WSI=0` is required: with Gamescope's WSI layer on, Gamescope shows only the newest image per refresh and drops the generated frames.

For smooth motion the game must hold a steady frame cap, and the display refresh rate must equal the cap times the multiplier:

| Game cap | Multiplier | Refresh rate |
|---|---|---|
| 30 | 2 | 60 Hz |
| 30 | 3 | 90 Hz |
| 25 | 2 | 50 Hz |
| 20 | 2 | 40 Hz |

If a game cannot hold its cap, lower the cap rather than raising the multiplier. Motion looks wavy when the refresh rate does not match: check the rate the display actually runs at, because the Quick Access slider can show a value that was not applied.

### Settings

| Variable | Values | Default |
|---|---|---|
| `HAQENGINE` | `1` turns the layer on | off |
| `DISABLE_HAQENGINE` | `1` turns it off even if `HAQENGINE` is set | |
| `HAQENGINE_MULTIPLIER` | `1` (pass-through) to `4` | `1` |
| `HAQENGINE_MODE` | `battery`, `quality` (experimental, based on AMD FSR 3 optical flow), `copy` (repeats frames, for testing) | `battery` |
| `HAQENGINE_PROFILE` | name of a `[game."…"]` section in the config file | matched by process name |
| `HAQENGINE_PACING` | `0` turns off the layer's present pacing | on |
| `HAQENGINE_MENU` | `0` turns off the menu fallback: a frame that is mostly still while a large, textured part slides or scrolls (a menu) shows the real frame instead of a generated one, as a scene cut does | on |
| `HAQENGINE_EXTRA_IMAGES` | `0` to `8`: images HaqEngine adds to the game's swapchain. At 2x it adds none when the game already asks for 3 or more, which keeps one fewer frame waiting for the screen; `1` restores the extra image | chosen by HaqEngine |
| `HAQENGINE_LOG` | a file path, or `off` | `~/.local/state/haqengine/haqengine.log` |
| `HAQENGINE_TIMING` | `1` logs GPU time per phase and where each present's time goes | off |
| `HAQENGINE_MEASURE` | `1` measures frame rate without generating | off |
| `HAQENGINE_CAP` | `10` to `240`: HaqEngine holds the game's real frame rate to this cap; `0` is off | off |
| `HAQENGINE_LOW_LATENCY` | `1`: with a cap, HaqEngine waits after showing a frame instead of before, so the game starts the next one later. It also eases the cap back while frames queue for the screen. Uneven game frame times show more | off |
| `HAQENGINE_CADENCE` | `auto` starts at 2x and steps up to `HAQENGINE_MULTIPLIER` only while the game cannot hold refresh ÷ multiplier; `fixed` always uses the multiplier | `fixed` |
| `HAQENGINE_REFRESH` | `20` to `240`: the display refresh for `auto`, when HaqEngine cannot measure it (games that set their own present ids) | measured |
| `HAQENGINE_LOAD_CAP` | `50` to `98`: lowers the cap slowly while the GPU stays busier than this percent; `0` is off | off |
| `HAQENGINE_OVERLAY` | `1` draws a status panel (multiplier, FPS, GPU time) in the top-left corner | off |

### Config file

`~/.config/haqengine/conf.toml` sets a default and per-game overrides. Environment variables win over the file. Changes are picked up while the game runs.

```toml
[default]
mode = "battery"
multiplier = 2

[game."Client-Win64-Shipping"]
multiplier = 3
```

The file takes the same settings in lower case without the prefix: `mode`, `multiplier`, `cadence`, `refresh`, `cap`, `load_cap` and `overlay` (`0` or `1`).

A game section applies when its name is the value of `HAQENGINE_PROFILE`, or else when it is the game's process name. Linux cuts process names to 15 characters, so a 15-character name such as `Client-Win64-Sh` also matches a section that starts with it, like `Client-Win64-Shipping`.

Before allocating, HaqEngine checks the GPU memory the driver reports as free and leaves room for the game; when there is not enough, generation stays off for that swapchain and the log says why.

### Log

Every 10 seconds the log shows, per swapchain, the real and output frame rates, the spread of real frame intervals, the added delay, HaqEngine's GPU time, and how often it fell back to a real frame (scene cuts, still screens). A large interval spread means the game itself is delivering frames unevenly.

At 1 MB the log moves to `haqengine.log.1`, replacing the previous one, and a new log starts, so at most about 2 MB is kept.

## Known limits

- Fast-moving thin details (hair, cloth edges) can flicker briefly on quick camera turns where an object uncovers the background.
- Frames the game delivers late (shader compilation, loading) cannot be filled: generation needs the next real frame.
- Games with anti-cheat may object to any Vulkan layer. Use at your own risk.

## Build

Requirements: Rust 1.85 or newer, and `glslangValidator` (package `glslang`) on the `PATH` or in `GLSLANG_VALIDATOR`.

```sh
cargo test --workspace
sh scripts/package.sh
```

`package.sh` builds the layer for `x86_64-unknown-linux-gnu` and writes `dist/haqengine-<version>-x86_64-linux.tar.gz`. To build on macOS, install `cargo-zigbuild` and run:

```sh
BUILD="cargo zigbuild" TARGET=x86_64-unknown-linux-gnu.2.28 sh scripts/package.sh
```

### Layout

| Path | Contents |
|---|---|
| `crates/haqengine-core` | Platform-free logic: settings, config, pacing, statistics, and CPU reference versions of every GPU pass |
| `crates/haqengine-layer` | The Vulkan layer (`libhaqengine.so`): loader interface, swapchain handling, frame generation |
| `crates/haqengine-shaders` | GLSL compute shaders, compiled to SPIR-V at build time |
| `crates/haqengine-gpu-tests` | A headless test runner that checks each GPU pass against the CPU reference on a real GPU |
| `third_party/fidelityfx` | Unmodified AMD FidelityFX SDK shaders used by Quality mode |
| `scripts` | Packaging, install and uninstall scripts |
| `assets` | Images used in this README |

The GPU tests need a Vulkan device, so they run on the Deck: build `haqengine-gpu-tests`, copy it over and run it (`--filter <name>` selects cases).

## About this project

HaqEngine is a personal hobby project, built in my spare time to improve my own gaming on the Steam Deck. It has no commercial purpose: it is free, has no paid features and is not sold or monetised in any way. It is shared openly in case it helps other players. Support and updates are provided on a best-effort basis.

## Licence

BSD 3-Clause, see `LICENSE`. The FidelityFX shaders in `third_party/fidelityfx` are MIT-licensed by AMD, see `THIRD_PARTY_NOTICES.txt`.

---

HaqGen and HaqEngine are personal, non-commercial hobby projects by [Enotherms](https://github.com/Enotherms), shared freely in case they help other players. Licensed under BSD 3-Clause.

Not affiliated with Lossless Scaling, lsfg-vk, Decky Loader or Valve.

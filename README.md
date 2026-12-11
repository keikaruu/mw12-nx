# NFS: Most Wanted (2012) - Nintendo Switch port

Static recompilation of the Xbox 360 version of Need for Speed: Most Wanted (2012) for Nintendo Switch.

Status: development preview. The Switch target is 30 FPS at stock clocks. Stable
30 FPS in gameplay is still a goal.

## Install on Switch

1. Download `mw12-nx-switch.zip` from [Releases](https://github.com/keikaruu/mw12-nx/releases) and extract it to the root of your SD card.
2. Extract your own Xbox 360 copy of Need for Speed: Most Wanted (2012) into `switch/mw12/game_root/`. Keep `DEFAULT.XEX`, `HAWAII.XEX.DLL` and `SHADERS.BNDL` directly in that folder.
3. For v0.1.0, [generate `mw12_shaders.bin` locally](docs/install-switch.md#2-generate-shaders-on-windows) and place it next to `mw12.nro`. Launch MW12 NX from the Homebrew Menu in title takeover mode.

[Full installation and source build guide](docs/install-switch.md)

This is an unofficial fan project. It has no affiliation with or endorsement
from Electronic Arts, Criterion Games, Microsoft or Nintendo.

## Layout
- `app/` - runtime: renderer, audio, input, kernel/XAM stubs
- `sdk/` - recompilation toolkit (ReXGlue) and patches
- `shaders/` - shader translation (XenosRecomp)
- `config/` - analysis entry points, manual function overrides
- `tools/` - ISO extraction, code regeneration, build scripts
- `docs/` - research notes

Game data lives outside the repo (e.g. `E:\NFS_MW12_NX_data\`).

# NFS: Most Wanted (2012) - Nintendo Switch port

Static recompilation of the Xbox 360 version of Need for Speed: Most Wanted (2012) for Nintendo Switch.

Status: development preview. The Switch target is 30 FPS at stock clocks. Stable
30 FPS in gameplay is still a goal.

## Install on Switch

Use your own Xbox 360 copy of Most Wanted (2012). See
[the installation guide](docs/install-switch.md) for the supported disc build,
local NRO and shader generation, and the SD card layout.

## Publishing

The public distribution is intended to contain port source and tools. The game
data, statically recompiled game code, NRO and shader library are produced locally
from the user's copy. See the [publishing checklist](docs/publishing.md).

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

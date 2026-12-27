<div align="center">

<img src="mw12-header.webp" alt="Need for Speed Most Wanted (2012)" width="100%">

# MW12 NX

**Need for Speed™ Most Wanted (2012) on Nintendo Switch**

[**Install in your browser**](https://keikaruu.github.io/mw12-nx/) · [**Download the update**](https://github.com/keikaruu/mw12-nx/releases/latest/download/mw12-nx-switch.zip) · [Release notes](https://github.com/keikaruu/mw12-nx/releases/latest)

</div>

MW12 NX is an unofficial Switch port of the Xbox 360 game, built using static recompilation. Bring your own supported Xbox 360 disc image. Game files are not included.

## First install

1. Open the [web installer](https://keikaruu.github.io/mw12-nx/) and select your ISO or XISO. The installer checks compatibility and prepares the universal build locally. Your disc image stays on your device.
2. Choose **Write directly to SD card** in Chrome or Edge, or **Create SD ZIP** and extract it to the root of your SD card.
3. Launch **MW12 NX** from the Homebrew Menu in title takeover mode. Album mode does not provide enough memory.

## Update an existing installation

[Download the update ZIP](https://github.com/keikaruu/mw12-nx/releases/latest/download/mw12-nx-switch.zip) and extract it to the SD card root. Merge the folders and replace only `switch/mw12/mw12.nro` and `switch/mw12/mw12.toml`. Back up custom settings first.

Keep your game files and saves. No ISO is required for updates. The old external shader library is no longer needed.

## Features

- Native Switch executable with a deko3d renderer and a 30 FPS target.
- Browser-based installation with local disc verification and bundled shaders.
- Persistent shader cache and local saves in `switch/mw12/user/`.
- Optional controller vibration. Set `input_vibracion = true` in `mw12.toml` to enable it.

## What's new in 0.2.5

- One universal NRO automatically selects the base game or a supported DLC version at startup. No separate launcher is required.
- Fixed missing function mappings during DLC loading and map access. Changed the storage and profile calls involved in a crash after pressing Start.
- Reduced executable size by compacting the function registration table and optimizing recompiled code for size. DLC audio mixing and filters now use native CPU routines.
- Bundled compressed shaders inside each NRO. The web and offline installers skip shader compilation. The console still builds its GPU cache as you play.
- Added a small local error log with build identification and crash details. Nothing is uploaded automatically.

### Choose one download

| File | When to use it | Installed NRO |
| --- | --- | ---: |
| `mw12-nx-switch.zip` | Universal (recommended). Base game, Ultimate Speed, Multiplayer Update 2 or both | 125.1 MiB |
| `mw12-nx-base.zip` | Base game only. DLC disabled | 58.7 MiB |
| `mw12-nx-update2.zip` | Multiplayer Update 2 required. Ultimate Speed optional | 67.0 MiB |

**First install** — use the [web installer](https://keikaruu.github.io/mw12-nx/) or open `mw12-installer.html` locally with your supported Xbox 360 disc image. Both install Universal. Launch via title takeover.

**Updating or switching builds** — back up custom settings. Extract one ZIP to the SD root, merging folders and replacing only `switch/mw12/mw12.nro` and `switch/mw12/mw12.toml`. Keep `game_root` and `user`. All three builds share saves and use separate caches.

### Optional DLC

In the web or offline installer, select the ISO and optionally one or both Xbox 360 LIVE files, then choose **Create SD ZIP** or **Write directly to SD card**. Keep the original filenames shown below. The installer extracts DLC and creates its content headers locally. Leave the DLC field empty for the base game.

For manual setup, extract the LIVE files with [import_mw12_dlc.py](https://github.com/keikaruu/mw12-nx/blob/main/tools/import_mw12_dlc.py) into a new staging folder and merge its `switch` directory onto the SD card. Extracted packages go under `switch/mw12/user/0000000000000000/45410961/00000002/`. Keep the complete contents of each package, with `HAWAII.XEX.DLL` directly inside its ID folder.

- Ultimate Speed — `4744C709F64182E37E509112D209582540C3920B45`
- Multiplayer Update 2 — `47EAB624A5D2D6D8415E0A639EE349608C05C5A945`

Universal checks known DLL fingerprints, preferring Update 2, then Ultimate Speed, then the base game. Other standalone packs and revisions are unverified. Game data and DLC packages must be supplied separately.

### Testing and bug reports

Experimental Switch builds. Archives and executable mappings were checked locally. These release binaries still need on-console testing. Stable 30 FPS is a target.

If something goes wrong, copy `switch/mw12/logs/rex/mw12.log` before restarting. Review it before sharing and include the build, installed DLC and steps to reproduce in your [issue](https://github.com/keikaruu/mw12-nx/issues). A hard freeze may leave no crash entry.

**Source** - [0.2.5 source snapshot](https://github.com/keikaruu/mw12-nx/releases/download/v0.2.5/mw12-nx-source-0.2.5.zip) and [build notes](https://github.com/keikaruu/mw12-nx/tree/main/tools/switch/025). Use the named archive. GitHub's automatic archives follow the original release tag, which predates the source update. The build scripts require local intermediate files and have not been tested from a clean checkout.

---

Independent fan project. Not affiliated with or endorsed by Electronic Arts, Criterion Games, Microsoft or Nintendo.

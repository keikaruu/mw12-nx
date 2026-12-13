<div align="center">

<img src="mw12-header.webp" alt="Need for Speed Most Wanted (2012)" width="100%">

# MW12 NX

**Need for Speed™ Most Wanted (2012) on Nintendo Switch**

[**Install in your browser**](https://keikaruu.github.io/mw12-nx/) · [**Download the update**](https://github.com/keikaruu/mw12-nx/releases/latest/download/mw12-nx-switch.zip) · [Release notes](https://github.com/keikaruu/mw12-nx/releases/latest)

</div>

MW12 NX is an unofficial Switch port of the Xbox 360 game, built using static recompilation. Bring your own supported Xbox 360 disc image. Game files are not included.

## First install

1. Open the [web installer](https://keikaruu.github.io/mw12-nx/) and select your ISO or XISO. The installer checks compatibility and generates shaders locally. Your disc image stays on your device.
2. Choose **Write directly to SD card** in Chrome or Edge, or **Create SD ZIP** and extract it to the root of your SD card.
3. Launch **MW12 NX** from the Homebrew Menu in title takeover mode. Album mode does not provide enough memory.

## Update an existing installation

[Download the update ZIP](https://github.com/keikaruu/mw12-nx/releases/latest/download/mw12-nx-switch.zip) and extract it to the SD card root. Merge the folders and replace only `switch/mw12/mw12.nro` and `switch/mw12/mw12.toml`. Back up custom settings first.

Keep your game files, shader library, cache and saves. **No ISO or shader regeneration required.**

## Features

- Native Switch executable with a deko3d renderer and a 30 FPS target.
- Browser-based installation with local disc verification and shader generation.
- Persistent shader cache and local saves in `switch/mw12/user/`.
- Optional controller vibration. Set `input_vibracion = true` in `mw12.toml` to enable it.

## What's new in 0.2.0

Streetlights and tunnel lights now stay lit, and distant reflections on wet roads render correctly. Performance is slightly better overall, with fewer stutters than 0.1.0. Dense city streets can still drop below 30 FPS, especially at night.

[Manual installation and build guide](docs/install-switch.md) · [Report an issue](https://github.com/keikaruu/mw12-nx/issues)

---

Independent fan project. Not affiliated with or endorsed by Electronic Arts, Criterion Games, Microsoft or Nintendo.

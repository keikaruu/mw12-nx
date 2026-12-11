# Switch port: plan and state

Reference: `E:\Tools\nfsmw-nx` (StevensND/nfsmw-nx, NFS MW 2005 on the Switch; **GPLv3**: a published build of this
project that includes its code must be GPLv3 too). Same base as ours: ReXGlue 0.10.0.

| Stage | What | State |
|---|---|---|
| S0 | Their Switch platform layer (memory, exceptions, threads, input, audio, window, presenter, perf) merged into our SDK; Windows build kept | done 2026-10-06 (PC: native and D3D12 still 30 fps) |
| S1 | Toolchain: devkitPro (devkitA64 GCC 16.1, libnx, portlibs zlib/expat/libdrm_nouveau) in `E:\devkitPro` | done 2026-10-06 |
| S2 | Mesa NVK for the Switch: danfromtico/mesa-switch @ 1a8c1a66d6f + `mesa/mesa-switch-nfsmw.patch`, built in MSYS2 + Rust | done 2026-10-06: SDK in `E:\Tools\mesa-switch\mesa-unified-install\opt\devkitpro\portlibs\switch` |
| S3 | Switch build of the game: `tools/switch/build_nro.ps1` -> `app/out/switch/mw12.nro` (no LTO yet) | done 2026-10-06: 67.6 MB NRO, `_start` at 0 |
| S4 | First boot on the console through a forwarder with a 39-bit address space (Atmosphère) | |
| S5 | Offline shaders (XenosRecomp -> SPIR-V shader library), measure on the console, optimise | |

S0 details: `patches/switch-layer-from-nfsmw-nx.patch` is their `sdk/` against clean ReXGlue 0.10.0 (tests, scripts,
docs and deletions dropped; FFmpeg files left out for now - FFmpeg is a submodule, its Switch config comes in S3).
Four hunks did not apply over our changes and were merged by hand: the PM4 read-pointer write-back inside
`ExecutePrimaryBuffer` (generic: publishes the GPU read position every 0x20+ dwords), `RexNativeVideoShutdown` in
`VulkanCommandProcessor::ShutdownContext`, and Switch-only perf counters in `IssueDraw` / pipeline creation.
Their docs worth reading before each stage: `docs/porting-another-game.md`, `toolchain.md`, `building.md`, `mesa.md`,
`platform-notes.md` (Horizon pitfalls: mapping limit 2001-0103, one exception stack, no std::thread::detach,
priorities, three cores).

## Toolchain layout (2026-10-06)

- devkitPro: `E:\devkitPro` (GUI installer; its own pacman in `E:\devkitPro\msys2` installs Switch portlibs).
- MSYS2 for the Mesa build: `E:\msys64` (CLANG64: clang/LLVM, SPIRV-LLVM-Translator, libclc, meson, ninja, cbindgen,
  mako; UCRT64 gcc for dlltool and the Rust linker).
- Rust: `E:\Tools
ust` (RUSTUP_HOME / CARGO_HOME there, GNU toolchain + `aarch64-unknown-linux-gnu` std,
  `bindgen-cli`); the user's PATH is not touched, the scripts set everything per process.
- mesa-switch: `E:\Tools\mesa-switch`; its build scripts were edited locally for these paths (C:/msys64 ->
  E:/msys64, C:/msys64/opt/devkitpro -> E:/devkitPro, clangarm64 -> clang64, /root/.cargo -> E:/Tools/rust).
  Rebuild: `E:/msys64/usr/bin/bash.exe -l tools/switch/build_mesa.sh` (about 3 minutes incremental).

## S3 notes (2026-10-06)

- `tools/switch/build_nro.ps1` configures `app/out/switch` with `tools/switch/cmake/switch-devkitA64.cmake` (from
  nfsmw-nx), `REXSDK_DIR=sdk` (the SDK is built from source for the console) and the Mesa SDK, then builds with
  Ninja; a first full build is about an hour on 6 jobs, relinks take a minute.
- The hawaii.xex module: Horizon has no dynamic loading, so the module is a static library there; its
  `ReXModule_Register`, `ReXModule_GetImageInfo`, `PPCImageConfig`, `PPCFuncMappings` are compiled under `_hawaii`
  names and `app/src/switch_modules.cpp` registers them through `rex::platform::RegisterStaticLibrary` (new in
  `dynlib.h`; `dynlib_switch.cpp` now looks registered libraries up by file stem).
- `mw12_codegen` is an empty target in the Switch build (codegen runs on the PC).
- FFmpeg (a submodule): Switch config header and the FFT/MDCT table cache from nfsmw-nx, saved as
  `patches/ffmpeg-switch.patch`.
- zstd removed from the NVK link line: devkitPro has no Switch zstd and our Mesa build has no zstd references.

## S4: first boot (instructions for the console)

SD card layout (`E:\NFS_MW12_NX_dump\switch_sd` holds the first two files):

```
sdmc:/switch/mw12/mw12.nro
sdmc:/switch/mw12/mw12.toml          (tools/switch/mw12.toml: data paths, native renderer, log file)
sdmc:/switch/mw12/game_root/...      (a copy of E:\NFS_MW12_NX_data: DEFAULT.XEX, HAWAII.XEX.DLL, ... 3.6 GB)
```

Start it through a forwarder with a **39-bit address space** (the nfsmw-nx README explains the forwarder options,
Sphaira can make one); album applet mode does not have enough memory. After a run, `sdmc:/switch/mw12/mw12.log`
(and crash reports written next to it) are what to bring back to the PC.

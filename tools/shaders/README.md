# Shader library tools

The game's 975 shaders (333 vertex, 642 pixel) are all in `SHADERS.BNDL` (resource type 0x8: block 0 is
the D3D shader object with the 2008+ container, signature `0x102A11xx`; block 1 is the microcode). They
are translated before the game runs: container -> HLSL (XenosRecomp) -> SPIR-V (DXC).

The Windows entry point takes an extracted game directory and generates the
library locally. See [the Switch installation guide](../../docs/install-switch.md).
The lower-level Bash pipeline takes a loaded Hawaii image directly:

    bash tools/shaders/build_library.sh <SHADERS.BNDL> <hawaii image.bin> <work dir>

then copy `<work dir>/mw12_shaders.bin` to the console (`/switch/mw12/`) or next to the PC executable. The steps:

| Step | Command |
|---|---|
| Extract the containers | `python tools/shaders/extract_mw12.py <data>/SHADERS.BNDL <dir>/containers` |
| Build the translator | See the Clang command below |
| Translate | `tools/shaders/out/mw12_hlsl.exe <dir>/containers <dir>/hlsl tools/shaders/shader_common.h` |
| Compile | `DXC=/path/to/dxc.exe bash tools/shaders/compile_spirv.sh <dir>` (errors in `<dir>/dxc.log`) |
| Constant table of a shader | `python tools/shaders/ctab.py <container.bin>` |
| Containers of the executable | `python tools/shaders/scan_image.py <hawaii_image.bin> <dir>/containers` (xv_/xp_) |
| Pack the library | `python tools/shaders/pack_library.py <dir> <dir>/mw12_shaders.bin` |
| Match runtime microcode | `python tools/shaders/match_runtime.py <dir>/containers <--dump_shaders dir>` |

With the SDK dependencies initialized, open an x64 Visual Studio Developer
PowerShell with Clang on PATH and run from the project directory:

```powershell
Set-Location tools/shaders
New-Item -ItemType Directory -Force out | Out-Null
clang++ -std=c++20 -O2 -DFMT_HEADER_ONLY -DXXH_INLINE_ALL -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -DNFSMW_RECOMP -DMW12_RECOMP -fms-extensions -I../../sdk/thirdparty/fmt/include -I../../sdk/thirdparty/xxHash -IXenosRecomp -include XenosRecomp/pch_min.h XenosRecomp/shader_recompiler.cpp mw12_hlsl.cpp -o out/mw12_hlsl.exe
```

`XenosRecomp/` is hedge-dev's translator (MIT) as modified by nfsmw-nx (`NFSMW_RECOMP`, GPL-3.0), with
this port's changes under `MW12_RECOMP`. `shader_common.h` is the contract with the renderer: constants
only through three dynamic UBOs, 32 fetch-constant slots (vertex shader samplers are slots 16 and up),
loop constants from the game, registers up to r127, explicit LOD in vertex shaders.

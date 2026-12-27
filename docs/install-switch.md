> For the 0.2.5 installer and DLC packages, see the [release guide](../README.md). For the variant sources, see [0.2.5 build notes](../tools/switch/025/README.md). The instructions below document the original 0.2.0 build.

# Install on Switch

Use an extracted copy of the Xbox 360 edition of **Need for Speed: Most Wanted
(2012)**. Extract the complete game partition of your own disc image using an
XDVDFS extractor if you start from an ISO. Preserve the directory structure and
put `DEFAULT.XEX`, `HAWAII.XEX.DLL` and `SHADERS.BNDL` directly in the extracted
directory. The shader command checks the three SHA-256 fingerprints of the
supported build before compiling. The release includes an offline HTML checker for verifying the disc image before extraction.

For example, with [xdvdfs](https://github.com/antangelo/xdvdfs):

```powershell
xdvdfs unpack "D:/My Xbox Disc.iso" "D:/nfs_mw12_nx_data"
```

## 1. Build the NRO locally

The current port links recompiled Xbox 360 code into the NRO. Generate the
guest modules from your own extracted copy and build the port with the patched
ReXGlue SDK and devkitA64. The current development procedure is in
[Switch build notes](switch-port.md). The host build also supplies the Windows
`mw12.exe` used in the next step. A clean checkout build is still a release gate.

For the source snapshot, initialize ReXGlue and its submodules at the pinned
version. The snapshot's replacement patches are relative to each dependency's
own checkout. Run this from the snapshot root:

```powershell
git clone https://github.com/rexglue/rexglue-sdk.git sdk
git -C sdk checkout --detach c94f5ebdcb3c9d1a460ca48e04f9758448f8d518
git -C sdk submodule update --init --recursive
$patches = (Resolve-Path patches).Path
git -C sdk apply "$patches/sdk-local.patch"
git -C sdk/thirdparty/FFmpeg apply "$patches/ffmpeg-local.patch"
git -C sdk/thirdparty/libmspack apply "$patches/libmspack-local.patch"
git -C sdk/thirdparty/moltenvk apply "$patches/moltenvk-local.patch"
```

For the current manifest layout, place the extracted directory beside the
project directory and name it `nfs_mw12_nx_data`. From an x64 Visual Studio
Developer PowerShell with CMake, Ninja and Clang on PATH:

```powershell
Push-Location sdk
cmake --preset win-amd64
cmake --build out/build/win-amd64 --config RelWithDebInfo
cmake --install out/build/win-amd64 --config RelWithDebInfo
Pop-Location

& ./sdk/out/install/win-amd64/bin/rexglue.exe codegen app/mw12_manifest.toml --ignore-stamp
python tools/switch/prepare_vectors.py
$sdkInstall = (Resolve-Path sdk/out/install/win-amd64).Path
Push-Location app
cmake --preset win-amd64-relwithdebinfo "-DCMAKE_PREFIX_PATH=$sdkInstall"
cmake --build --preset win-amd64-relwithdebinfo
cmake --build --preset win-amd64-relwithdebinfo
Pop-Location
Copy-Item "$sdkInstall/bin/rexruntime*.dll","$sdkInstall/bin/rexgpu-xenos*.dll" app/out/build/win-amd64-relwithdebinfo/
```

Build Mesa for Switch using [mesa-switch](https://github.com/danfromtico/mesa-switch)
and the snapshot patch. Use the upstream toolchain instructions and run
`build-unified.sh` from the patched checkout. The build needs devkitPro
including libnx and deko3d, and the MSYS2 toolchain used by mesa-switch.

```powershell
git clone https://github.com/danfromtico/mesa-switch.git D:/mesa-switch
git -C D:/mesa-switch checkout --detach 0ff52079ca9e9e837ed27eb95a8d239f439a1864
git -C D:/mesa-switch apply "$patches/mesa-switch-local.patch"
```

Provide the patched Mesa sources, generated Mesa headers and installed Switch
portlibs to the Switch build:

```powershell
$devkit = "D:/devkitPro"
$mesa = "D:/mesa-switch"
$nvk = "$mesa/mesa-unified-install/opt/devkitpro/portlibs/switch"
$root = (Get-Location).Path
$env:DEVKITPRO = $devkit
cmake -S app -B app/out/switch -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$root/tools/switch/cmake/switch-devkitA64.cmake" "-DDEVKITPRO=$devkit" "-DREXSDK_DIR=$root/sdk" "-DREXGLUE_SWITCH_NVK_SDK=$nvk" "-DMW12_MESA_SOURCE=$mesa" "-DMW12_MESA_BUILD=$mesa/builddir-unified" -DMW12_DEKO3D=ON
cmake --build app/out/switch
```

## 2. Generate shaders on Windows

Use Python 3.11 or later, the Windows PC build with its DLLs beside it, DXC
with SPIR-V support, and the local XenosRecomp translator. The
[shader tools guide](../tools/shaders/README.md) shows how to build the
translator with Clang and the SDK headers.

From the project directory, with the PC game closed, run:

```powershell
python tools/shaders/build_library.py "D:/My Xbox Dump" "D:/MW12 Setup" --pc-exe app/out/build/win-amd64-relwithdebinfo/mw12.exe --dxc "D:/dxc/bin/x64/dxc.exe"
```

The command starts the local PC build briefly to read the executable's embedded
shaders. It uses temporary save and cache directories, closes that process when
the image is ready, and writes `mw12_shaders.bin` to the output directory.
Keep that file local. With an existing loaded Hawaii image, use
`--image path/to/hawaii_image.bin` in place of `--pc-exe`.

## 3. Copy the files to your SD card

```text
switch/mw12/
  mw12.nro           from your local Switch build
  mw12.toml          from tools/switch/mw12.toml
  mw12_shaders.bin   from the previous step
  game_root/         contents of your extracted Xbox 360 game directory
```

Open the homebrew menu in full-memory title takeover mode. If you use a
forwarder, set the address space to 39 bits. Album applet mode has insufficient
memory. Save data goes under `switch/mw12/user/`.

### Switch renderer configurations

Use `tools/switch/build_nro.ps1 -Deko3d` for development with runtime draw diagnostics.
Add `-Shipping` for the optimized build with lean recording enabled. This fixes draw logging,
setup and binding verification, texture mask profiling, shader skipping, GPU draw skipping
and pixel constant overrides to their normal gameplay settings. Other settings, including
controller vibration, still come from the TOML. Both builds use the release directory layout.

To test constant upload boundaries, compile `tools/switch/test_constant_ranges.cpp`
with a C++20 host compiler and assertions enabled, then run the executable.

### Building the 0.2.0 release

For the restored 0.2.0 sources, check out [3f94874](https://github.com/keikaruu/mw12-nx/commit/3f94874059bc9ba51e96ba896cb37831d7c7f835) before following the build steps.
The original v0.2.0 tag points to the earlier source snapshot. It has been left in place
to keep existing links stable. The restored revision includes the streetlight and wet-road
fixes, the Switch SDK patch, and the matching TOML. Generate guest code locally from your
own copy. The shipping specialization on main was added after 0.2.0.

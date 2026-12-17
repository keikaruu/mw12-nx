# Build the Nintendo Switch NRO of the game (app/out/switch/mw12.nro).
#   powershell -ExecutionPolicy Bypass -File tools\switch\build_nro.ps1 [-Jobs 6] [-Reconfigure] [-Lto]
# -Lto: link-time optimisation of everything (the generated code included) in app/out/switch_lto; its link takes
# long and much memory (-LtoJobs partitions optimised in parallel).
# Needs devkitPro (E:\devkitPro), the Mesa NVK SDK built by tools/switch/build_mesa.sh and the generated code
# (app/generated, made by the PC build's codegen). PATH changes are local to this process.
# CMake runs through Start-Process: Windows PowerShell 5.1 turns any stderr line of a native program (a plain
# CMake warning) into an error.
# (Counters are not atomic: A57 has no LSE and atomic increments were ldxr/stxr loops, several-fold slower; a few
# lost increments do not change the proportions PGO uses.)
# -Pgo generate: an instrumented LTO build in app/out/switch_pgogen whose counters the game writes to
#   sdmc:/switch/mw12/pgo every 60 s from its 4th minute (gpu_system.cpp); copy that folder to -ProfileDir.
# -Pgo use: an LTO build in app/out/switch_pgouse optimised with the profile in -ProfileDir (functions the run
#   never reached are optimised as usual: -fprofile-partial-training).
# -Order <file.ld>: the hottest functions first in .text (ld --section-ordering-file, made by
#   tools/switch/hot_order.py from console profiles); needs -Reconfigure when it changes.
# -LtoGame: LTO of the generated game code only (target mw12_hawaii_xex, through MW12_PROFILE_FLAGS); the renderer and
#   the SDK are compiled as usual (2026-11-17, cpu-path-plan stage 4b: whole-program LTO slowed the record thread by
#   3-4 ms a frame). In app/out/switch_ltogame (+ _order with -Order).
# -LtoSdkNoRenderer: -LtoGame plus LTO of the ReXGlue SDK's own targets (MW12_SDK_COMPILE_FLAGS, app/CMakeLists.txt);
#   the renderer (mw12 target) is compiled without LTO as before. In app/out/switch_ltosdk (+ _order with -Order).
param(
    [int]$Jobs = 6,
    [switch]$Reconfigure,
    [switch]$Lto,
    [switch]$LtoGame,
    [switch]$LtoSdkNoRenderer,
    [switch]$Deko3d,
    [switch]$Shipping,
    [int]$LtoJobs = 6,
    [ValidateSet('', 'generate', 'use')][string]$Pgo = '',
    [string]$ProfileDir = 'E:/NFS_MW12_NX_dump/pgo/profile',
    [string]$Order = '',
    [string]$DevkitPro = 'E:/devkitPro',
    [string]$MesaSdk = 'E:/Tools/mesa-switch/mesa-unified-install/opt/devkitpro/portlibs/switch'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path -replace '\\', '/'
if ($Pgo) { $Lto = $true }
$out = if ($Pgo) { "$root/app/out/switch_pgo$Pgo" } elseif ($Lto) { "$root/app/out/switch_lto" } else { "$root/app/out/switch" }
if ($Order -and -not $LtoGame) { $Lto = $true; $out = "$root/app/out/switch_lto_order" }
if ($LtoSdkNoRenderer) { $LtoGame = $true }
if ($LtoGame) {
    if ($Pgo -or $Lto) { throw "-LtoGame cannot be combined with -Lto or -Pgo" }
    if ($LtoSdkNoRenderer) {
        $out = if ($Order) { "$root/app/out/switch_ltosdk_order" } else { "$root/app/out/switch_ltosdk" }
    } else {
        $out = if ($Order) { "$root/app/out/switch_ltogame_order" } else { "$root/app/out/switch_ltogame" }
    }
}
# The gcda files are named from the object paths with this build directory stripped, so the generate and use
# builds (different directories) agree on them. Ninja hands GCC the object paths with backslashes: the prefix must
# match them as written (with forward slashes GCC kept the whole path, "E:" included - no such file on the SD).
$outWin = $out -replace '/', '\'
# The profile flags go on the generated game code only (MW12_PROFILE_FLAGS, app/CMakeLists.txt); the link gets
# -fprofile-generate for libgcov, and the runtime only MW12_PGO_GENERATE (the periodic dumps, gpu_system.cpp).
$profileFlags = switch ($Pgo) {
    # -fno-profile-values: value profiling (indirect calls) writes a TLS variable, and some guest threads run with no
    # TLS block (thread pointer 0): the instrumented NRO faulted at startup on "ldr x0, [x4, x0]" with x4 = 0.
    'generate' { "-fprofile-generate=sdmc:/switch/mw12/pgo -fno-profile-values -fprofile-update=single -fprofile-prefix-path=$outWin" }
    # -fprofile-correction: the counters were not atomic (single), so threads lost increments and some functions'
    # profiles are not flow-consistent (GCC stops on them otherwise).
    'use' { "-fprofile-use=$ProfileDir -fprofile-correction -fprofile-prefix-path=$outWin -fprofile-partial-training -Wno-missing-profile -Wno-coverage-mismatch" }
    default { "" }
}
$pgoFlags = if ($Pgo -eq 'generate') { "-DMW12_PGO_GENERATE" } else { "" }
$linkFlags = switch ($Pgo) {
    'generate' { "-fprofile-generate -fprofile-update=single -Wl,--wrap=fopen" }
    # GCC wants the profile flags at the LTO link too (the whole-program step reads them).
    'use' { "-fprofile-use -fprofile-correction -fprofile-partial-training" }
    default { "" }
}
if ($Order) { $linkFlags = "$linkFlags -Wl,--section-ordering-file,$($Order -replace '\\', '/')" }
# Run after host codegen. Re-running on already prepared modules is safe.
& python "$root/tools/switch/prepare_vectors.py"
if ($LASTEXITCODE -ne 0) { throw "Switch vector preparation failed" }

$env:PATH = "E:\Tools\CMake\bin;E:\Tools\Ninja;$env:PATH"
$env:DEVKITPRO = $DevkitPro
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-CMake([string]$name, [string[]]$arguments) {
    $quoted = $arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $p = Start-Process -FilePath 'cmake' -ArgumentList $quoted -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$out/$name.log" -RedirectStandardError "$out/$name.err"
    if ($p.ExitCode) { throw "cmake ($name) failed with $($p.ExitCode), see $out/$name.log and $name.err" }
}

if ($Reconfigure -or -not (Test-Path "$out/CMakeCache.txt")) {
    # Built in a variable: in a command's arguments PowerShell takes "+" for one more argument.
    $configure = @('-S', "$root/app", '-B', $out, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_TOOLCHAIN_FILE=$root/tools/switch/cmake/switch-devkitA64.cmake", "-DDEVKITPRO=$DevkitPro",
        "-DREXSDK_DIR=$root/sdk", "-DREXGLUE_SWITCH_NVK_SDK=$MesaSdk")
    if ($Lto) {
        $configure += @("-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -flto=auto -fno-fat-lto-objects $pgoFlags",
            "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -flto=auto -fno-fat-lto-objects $pgoFlags",
            # -fno-ipa-reference: GCC 16.1's IPA "static-var" pass segfaulted (internal compiler error) in the
            # whole-program step from 67e4b09 on; the pass only refines what functions may read or write.
            "-DCMAKE_EXE_LINKER_FLAGS_RELEASE=-O3 -flto=$LtoJobs -flto-partition=balanced -fno-ipa-reference $linkFlags",
            "-DMW12_PROFILE_FLAGS=$profileFlags")
    } elseif ($LtoGame) {
        # LTO objects for the generated game code only; the link runs the whole-program step over them and takes the
        # other objects as they are.
        $configure += @("-DCMAKE_EXE_LINKER_FLAGS_RELEASE=-O3 -flto=$LtoJobs -flto-partition=balanced -fno-ipa-reference $linkFlags",
            "-DMW12_PROFILE_FLAGS=-flto=auto -fno-fat-lto-objects")
        if ($LtoSdkNoRenderer) {
            $configure += "-DMW12_SDK_COMPILE_FLAGS=-flto=auto -fno-fat-lto-objects"
        }
    }
    Invoke-CMake 'configure' $configure
}
# The renderer's backend (MW12_DEKO3D: deko3d, no NVK at run time). Set on every build: the define is on the mw12
# target only, so switching recompiles the renderer, not the generated code.
if ($Shipping -and !$Deko3d) { throw "-Shipping requires -Deko3d" }
Invoke-CMake 'backend' @("-DMW12_SHIPPING=$(if ($Shipping) { 'ON' } else { 'OFF' })", '-S', "$root/app", '-B', $out, "-DMW12_DEKO3D=$(if ($Deko3d) { 'ON' } else { 'OFF' })")
$start = Get-Date
Invoke-CMake 'build' @('--build', $out, '-j', "$Jobs")
Write-Output "Built $out/mw12.nro in $([int]((Get-Date) - $start).TotalMinutes) min"

#!/bin/bash
# Builds the shader library (mw12_shaders.bin) from the user's own copy of the game, on the user's PC. Nothing the
# game contains is in this repository: the shaders are extracted from their SHADERS.BNDL and executable image,
# translated, patched by our override scripts, compiled and packed in <work dir>; the result is then copied to the
# console (/switch/mw12/mw12_shaders.bin) or next to the PC executable.
#
#   bash tools/shaders/build_library.sh <SHADERS.BNDL> <hawaii image.bin> <work dir> [jobs]
#
# Needs tools/shaders/out/mw12_hlsl.exe (build_translator.cmd) and DXC (DXC=..., default E:/Tools/dxc).
set -eu
BNDL=$1
IMAGE=$2
DIR=$3
JOBS=${4:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
DXC=${DXC:-/e/Tools/dxc/bin/x64/dxc.exe}
mkdir -p "$DIR/containers" "$DIR/hlsl" "$DIR/spirv"

echo "1/6 extract the shader containers"
python "$HERE/extract_mw12.py" "$BNDL" "$DIR/containers"
python "$HERE/scan_image.py" "$IMAGE" "$DIR/containers"

echo "2/6 translate (XenosRecomp)"
"$HERE/out/mw12_hlsl.exe" "$DIR/containers" "$DIR/hlsl" "$HERE/shader_common.h" > "$DIR/hlsl.log" 2>&1
tail -1 "$DIR/hlsl.log"

echo "3/6 overrides (our patches applied to the translation, in $DIR/overrides)"
python "$HERE/make_shadow_gather.py" "$DIR" --force | tail -1
python "$HERE/make_fxaa_override.py" "$DIR"

echo "4/6 compile to SPIR-V"
DXC="$DXC" bash "$HERE/compile_spirv.sh" "$DIR" "$JOBS" | tail -1

echo "5/6 Direct3D's internal shaders (ours, written by hand)"
for f in "$HERE"/internal/iv_*.hlsl; do
  "$DXC" -spirv -T vs_6_6 -E main -HV 2021 -fspv-target-env=vulkan1.2 -fvk-use-dx-layout \
    -Fo "$DIR/spirv/$(basename "$f" .hlsl).spv" "$f"
done

echo "6/6 pack"
python "$HERE/pack_library.py" "$DIR" "$DIR/mw12_shaders.bin"

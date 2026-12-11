#!/bin/bash
# Compiles every translated shader (<dir>/hlsl/*.hlsl) to SPIR-V (<dir>/spirv/*.spv) with DXC, in parallel.
#   bash tools/shaders/compile_spirv.sh <dir> [jobs]
# Failures go to <dir>/dxc.log with the shader name; the exit status is the number of failures (capped).
set -u
DIR=$1
JOBS=${2:-10}
DXC=${DXC:-/e/Tools/dxc/bin/x64/dxc.exe}
mkdir -p "$DIR/spirv" "$DIR/dxc_err"
rm -f "$DIR"/dxc_err/*.txt
compile() {
  f=$1; base=$(basename "$f" .hlsl)
  # A replacement made by the override scripts in <dir>/overrides wins over the translation (game-derived: they
  # live with the user's data, never in this repository).
  if [[ -f "$OVERRIDES/$base.hlsl" ]]; then f="$OVERRIDES/$base.hlsl"; fi
  if [[ "$base" == p_* || "$base" == xp_* ]]; then profile=ps_6_6; extra=(); else profile=vs_6_6; extra=(); fi
  "$DXC" -spirv -T "$profile" -E main -HV 2021 -fspv-target-env=vulkan1.2 -fvk-use-dx-layout \
    "${extra[@]}" -Fo "$DIR/spirv/$base.spv" "$f" > "$DIR/dxc_err/$base.txt" 2>&1 \
    && rm -f "$DIR/dxc_err/$base.txt"
}
export -f compile
OVERRIDES=$DIR/overrides
export DIR DXC OVERRIDES
ls "$DIR"/hlsl/*.hlsl | xargs -P "$JOBS" -I{} bash -c 'compile "$@"' _ {}
failed=$(ls "$DIR"/dxc_err/*.txt 2>/dev/null | wc -l)
cat "$DIR"/dxc_err/*.txt > "$DIR/dxc.log" 2>/dev/null
echo "spirv: $(ls "$DIR"/spirv/*.spv 2>/dev/null | wc -l), failed: $failed"
exit $(( failed > 100 ? 100 : failed ))

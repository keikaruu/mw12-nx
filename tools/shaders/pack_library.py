"""Packs the translated shaders into the renderer's library file (mw12_shaders.bin).

  python tools/shaders/pack_library.py <dir> <output file>

<dir> holds containers/ (extract_mw12.py), hlsl/ (mw12_hlsl.exe: *.vfetch lists) and spirv/
(compile_spirv.sh). Little-endian layout:
  header: 'MW12SHDR', u32 version (2), u32 shader count
  per shader: u32 type (0 vertex, 1 pixel), u64 resource id, u32 microcode dwords, u32 vertex fetch
              count, u32 SPIR-V bytes, u32 float constant window (version 2), then the microcode (dwords as the
              GPU reads them, host order), the vertex fetch instruction addresses (u32 each), the SPIR-V (padded
              to 4 bytes)
The float constant window: the registers the shader's constant table declares (first | end << 16, the arrays
it addresses relatively included), 0xFFFFFFFF when unknown.
The renderer finds a pixel shader by its microcode and a vertex shader by its microcode with the
3 words of every vertex fetch ignored (D3D rewrites those for the vertex declaration).

Direct3D's internal shaders (loaded with IM_LOAD_IMMEDIATE, in no container) are written by hand in
tools/shaders/internal (iv_/ip_<FNV-1a of the run-time microcode>.hlsl, a .vfetch list next to each),
compiled into <dir>/spirv like the others. They are packed with type bit 9 set, the run-time hash as the
resource id and no microcode: the renderer matches them by that hash.
"""
import re
import struct
import sys
from pathlib import Path

UNKNOWN_WINDOW = 0xFFFFFFFF


def container_code(data):
    _, virtual_size, _, _, _, _, shader_offset = struct.unpack_from('>7I', data, 0)
    physical_offset, size = struct.unpack_from('>II', data, shader_offset)
    start = virtual_size + physical_offset
    return struct.unpack_from(f'>{size // 4}I', data, start)


def constant_window(hlsl_path):
    """The float constants the translated shader's constant table declares: (first, end) packed, from the
    VertexShaderConstants / PixelShaderConstants cbuffer XenosRecomp writes (float4 name[count] : packoffset(cN))."""
    if not hlsl_path.exists():
        return UNKNOWN_WINDOW
    text = hlsl_path.read_text(errors='replace')
    block = re.search(r'^cbuffer (?:Vertex|Pixel)ShaderConstants : register\(b[01], space4\)\s*\{(.*?)^\};', text,
                      re.S | re.M)
    if not block:
        return 0  # no float constants
    first, end = 256, 0
    for line in block.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = re.fullmatch(r'float4 \w+(?:\[(\d+)\])? : packoffset\(c(\d+)\);', line)
        if not m:
            return UNKNOWN_WINDOW  # something this parser does not know: the whole block
        count = int(m.group(1) or 1)
        register = int(m.group(2))
        first = min(first, register)
        end = max(end, register + count)
    if end <= first:
        return 0
    return first | (min(end, 256) << 16)


def main():
    root = Path(sys.argv[1])
    out = bytearray(b'MW12SHDR')
    # Containers without SPIR-V (the memexport job kick, run on the CPU by the renderer) are left out.
    entries = [p for p in sorted((root / 'containers').glob('*.bin')) if (root / 'spirv' / (p.stem + '.spv')).exists()]
    out += struct.pack('<II', 2, len(entries))
    windows = {}
    for path in entries:
        kind, resource = path.stem.split('_')
        code = container_code(path.read_bytes())
        vfetch_path = root / 'hlsl' / (path.stem + '.vfetch')
        vfetch = [int(x) for x in vfetch_path.read_text().split()] if vfetch_path.exists() else []
        spirv = (root / 'spirv' / (path.stem + '.spv')).read_bytes()
        window = constant_window(root / 'hlsl' / (path.stem + '.hlsl'))
        windows[window] = windows.get(window, 0) + 1
        # v_/p_: SHADERS.BNDL resources; xv_/xp_: containers of the executable (scan_image.py), keyed
        # by image offset with bit 63 set.
        resource_id = int(resource, 16) | (1 << 63 if kind.startswith('x') else 0)
        out += struct.pack('<IQIIII', 0 if kind.endswith('v') else 1, resource_id, len(code), len(vfetch),
                           len(spirv), window)
        out += struct.pack(f'<{len(code)}I', *code)
        out += struct.pack(f'<{len(vfetch)}I', *vfetch)
        out += spirv + b'\0' * (-len(spirv) % 4)
    internal_dir = Path(__file__).parent / 'internal'
    internal = [p for p in sorted(internal_dir.glob('i[vp]_*.hlsl')) if (root / 'spirv' / (p.stem + '.spv')).exists()]
    for path in internal:
        kind, run_time_hash = path.stem.split('_')
        vfetch = [int(x) for x in (internal_dir / (path.stem + '.vfetch')).read_text().split()]
        spirv = (root / 'spirv' / (path.stem + '.spv')).read_bytes()
        out += struct.pack('<IQIIII', 0x200 | (0 if kind == 'iv' else 1), int(run_time_hash, 16), 0, len(vfetch),
                           len(spirv), UNKNOWN_WINDOW)
        out += struct.pack(f'<{len(vfetch)}I', *vfetch)
        out += spirv + b'\0' * (-len(spirv) % 4)
    struct.pack_into('<I', out, 12, len(entries) + len(internal))
    Path(sys.argv[2]).write_bytes(out)
    known = [w for w in windows if w != UNKNOWN_WINDOW]
    registers = sum(((w >> 16) - (w & 0xFFFF)) * n for w, n in windows.items() if w != UNKNOWN_WINDOW)
    shaders = sum(windows[w] for w in known)
    print(f'{len(entries)} shaders + {len(internal)} internal, {len(out)} bytes -> {sys.argv[2]}; constant windows: '
          f'{shaders} known ({registers / max(shaders, 1):.1f} registers on average), '
          f'{windows.get(UNKNOWN_WINDOW, 0)} unknown')


if __name__ == '__main__':
    main()

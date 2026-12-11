"""Prints the D3D constant table of shader containers (tools/shaders/extract_mw12.py output).

  python tools/shaders/ctab.py <container.bin> [...]
"""
import struct
import sys

SETS = ['bool', 'int4', 'float4', 'sampler']


def cstr(data, at):
    end = data.index(b'\0', at)
    return data[at:end].decode('latin-1')


def dump(path):
    d = open(path, 'rb').read()
    flags, vsize, psize, _, ctab_off, def_off, shader_off = struct.unpack_from('>7I', d, 0)
    print(f'{path}: flags {flags:#x} virtual {vsize:#x} physical {psize:#x} ctab {ctab_off:#x} '
          f'defs {def_off:#x} shader {shader_off:#x}')
    if not ctab_off:
        return
    # The table's offsets are relative to its own start, which is 4 bytes after its size field... the
    # container stores D3DXSHADER_CONSTANTTABLE right after a u32 size.
    base = ctab_off + 4
    size, creator, version, count, info, flags2, target = struct.unpack_from('>7I', d, ctab_off + 4)
    print(f'  version {version:#x} constants {count} creator "{cstr(d, base + creator) if creator else ""}"')
    for i in range(count):
        name, rset, reg, regcount, _, type_info, default = struct.unpack_from('>IHHHHII', d, base + info + i * 20)
        print(f'  {SETS[rset] if rset < 4 else rset:7} {reg:4} x{regcount:<3} {cstr(d, base + name)}')


for p in sys.argv[1:]:
    dump(p)

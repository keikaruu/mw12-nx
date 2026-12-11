"""Writes every shader of SHADERS.BNDL as a standalone Xbox 360 shader container (XenosRecomp's input).

  python tools/shaders/extract_mw12.py <SHADERS.BNDL> <output folder>

A shader resource (type 0x8) has two memory blocks: block 0 is the game's D3D shader object, with the
shader container (signature 0x102A11xx) inside it; block 1 is the microcode (physical memory). The
container's tables point past its virtual part into the physical part, so the file is the virtual part
followed by the physical part. Names: <v|p>_<resource id>.bin.
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bndl import Bundle  # noqa: E402

SHADER_TYPE = 0x8


def main():
    bundle = Bundle(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    counts = {'v': 0, 'p': 0}
    for e in bundle.entries:
        if e.type != SHADER_TYPE:
            continue
        obj = bundle.block(e, 0)
        code = bundle.block(e, 1)
        at = obj.find(b'\x10\x2a\x11')
        if at < 0 or at % 4:
            raise ValueError(f'{e.id:#x}: no shader container')
        flags, virtual_size, physical_size = struct.unpack_from('>III', obj, at)
        if at + virtual_size > len(obj) or physical_size > len(code):
            raise ValueError(f'{e.id:#x}: container sizes {virtual_size:#x}/{physical_size:#x} do not fit')
        kind = 'p' if (flags & 1) == 0 else 'v'
        counts[kind] += 1
        (out / f'{kind}_{e.id:016x}.bin').write_bytes(obj[at:at + virtual_size] + code[:physical_size])
    print(f'{counts["v"]} vertex shaders, {counts["p"]} pixel shaders -> {out}')


if __name__ == '__main__':
    main()

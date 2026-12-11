"""Finds shader containers in a loaded game image (e.g. E:/NFS_MW12_NX_dump/hawaii_image.bin) and writes
them like extract_mw12.py does (x<v|p>_<offset>.bin): the D3D library inside the executable has its own
shaders (clears, copies, video...) that SHADERS.BNDL does not.

  python tools/shaders/scan_image.py <image.bin> <output folder> [base address]

A container is accepted when its signature is 0x102A11xx, its sizes are plausible, its constant table
version token is a vs_3_0/ps_3_0 one and its microcode lies inside the image.
"""
import struct
import sys
from pathlib import Path


def main():
    data = Path(sys.argv[1]).read_bytes()
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    at = data.find(b'\x10\x2a\x11')
    while at >= 0:
        if at % 4 == 0 and at + 0x24 <= len(data):
            flags, vsize, psize, _, ctab, defs, shader = struct.unpack_from('>7I', data, at)
            ok = (0 < vsize < 0x10000 and 0 < psize < 0x40000 and 0 < ctab < vsize and shader < vsize
                  and at + vsize + psize <= len(data))
            if ok:
                version = struct.unpack_from('>I', data, at + ctab + 4 + 8)[0]
                ok = version in (0xFFFE0300, 0xFFFF0300)
            if ok:
                kind = 'p' if (flags & 1) == 0 else 'v'
                (out / f'x{kind}_{at:08x}.bin').write_bytes(data[at:at + vsize + psize])
                found += 1
        at = data.find(b'\x10\x2a\x11', at + 1)
    print(f'{found} containers -> {out}')


if __name__ == '__main__':
    main()

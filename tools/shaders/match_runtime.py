"""Matches the microcode the game ran (--dump_shaders=<dir>: shader_<hash>.ucode.bin.<vert|frag>, host-order
dwords) against the shader library inputs (tools/shaders/README.md).

  python tools/shaders/match_runtime.py <library dir> <runtime dump folder>

A pixel shader matches when its microcode is a container's microcode word for word. A vertex shader
matches a container of the same size when every word outside that container's vertex fetches
(<name>.vfetch from mw12_hlsl.exe) is equal: D3D rewrites the fetches for the vertex declaration.
"""
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_library import container_code  # noqa: E402


def main():
    root = Path(sys.argv[1])
    pixel = {}
    vertex_by_size = defaultdict(list)
    for p in (root / 'containers').glob('*.bin'):
        code = container_code(p.read_bytes())
        if p.stem.split('_')[0].endswith('p'):
            pixel[tuple(code)] = p.stem
        else:
            vf = root / 'hlsl' / (p.stem + '.vfetch')
            skip = set()
            for a in (int(x) for x in vf.read_text().split()) if vf.exists() else []:
                skip.update((a * 3, a * 3 + 1, a * 3 + 2))
            vertex_by_size[len(code)].append((p.stem, code, skip))
    found = defaultdict(int)
    unmatched = []
    names = defaultdict(set)
    for p in Path(sys.argv[2]).glob('shader_*.ucode.bin.*'):
        raw = p.read_bytes()
        code = struct.unpack(f'<{len(raw) // 4}I', raw)
        if p.suffix == '.frag':
            name = pixel.get(tuple(code))
            if name:
                found['pixel'] += 1
                names['pixel'].add(name)
            else:
                unmatched.append((p.name, len(code)))
            continue
        hits = [n for n, c, skip in vertex_by_size.get(len(code), [])
                if all(c[k] == code[k] for k in range(len(code)) if k not in skip)]
        if len(hits) == 1:
            found['vertex'] += 1
            names['vertex'].add(hits[0])
        else:
            unmatched.append((p.name, len(code), f'{len(hits)} candidates'))
    print(f'matched: {dict(found)} (distinct library shaders: pixel {len(names["pixel"])}, '
          f'vertex {len(names["vertex"])}); unmatched: {len(unmatched)}')
    for u in unmatched[:20]:
        print('  ', *u)


if __name__ == '__main__':
    main()

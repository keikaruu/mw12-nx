"""Reader for the game's Bundle 2 files (*.BNDL, Xbox 360, big-endian, format version 5).

  python tools/bndl.py <file.BNDL>                 summary: resource count per type, sizes
  python tools/bndl.py <file.BNDL> --dump <dir>    every resource's memory blocks as <dir>/<type>_<id>_<block>.bin

Header (0x28 bytes): 'bnd2', u16 version, u16 platform, u32 debug data offset, u32 resource count,
u32 entry table offset, u32 data offsets[4] (one per memory type), u32 flags (1 = zlib-compressed).
Entry (0x48 bytes): u64 id, u32 uncompressed size (top 4 bits = log2 alignment)[4], u32 size on disk[4],
u32 offset in data block[4], u32 import offset, u32 type id, u16 import count, u8 flags, u8 stream index.
"""
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path


class Entry:
    __slots__ = ('id', 'sizes', 'disk_sizes', 'offsets', 'import_offset', 'type', 'import_count', 'flags',
                 'stream')


class Bundle:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        d = self.data
        if d[:4] != b'bnd2':
            raise ValueError(f'{path}: not a bnd2 bundle')
        (self.version, self.platform, self.debug_offset, count, table, *offsets, self.flags) = struct.unpack_from(
            '>HHIII4II', d, 4)
        self.data_offsets = offsets
        self.entries = []
        for i in range(count):
            o = table + i * 0x48
            e = Entry()
            e.id = struct.unpack_from('>Q', d, o)[0]
            e.sizes = struct.unpack_from('>4I', d, o + 0x08)
            e.disk_sizes = struct.unpack_from('>4I', d, o + 0x18)
            e.offsets = struct.unpack_from('>4I', d, o + 0x28)
            e.import_offset, e.type, e.import_count, e.flags, e.stream = struct.unpack_from('>IIHBB', d, o + 0x38)
            self.entries.append(e)

    def block(self, e, i):
        """Memory block i (0 = main memory, 1 = graphics memory...) of a resource, decompressed."""
        size = e.sizes[i] & 0x0FFFFFFF
        if not size:
            return b''
        start = self.data_offsets[i] + e.offsets[i]
        raw = self.data[start:start + (e.disk_sizes[i] or size)]
        if self.flags & 1:
            raw = zlib.decompress(raw)
        return raw[:size]


def main():
    b = Bundle(sys.argv[1])
    print(f'version {b.version} platform {b.platform} flags {b.flags:#x} resources {len(b.entries)} '
          f'data offsets {[hex(x) for x in b.data_offsets]}')
    per_type = Counter()
    bytes_per_type = Counter()
    for e in b.entries:
        per_type[e.type] += 1
        bytes_per_type[e.type] += sum(s & 0x0FFFFFFF for s in e.sizes)
    for t, n in sorted(per_type.items()):
        print(f'  type {t:#06x}: {n:5} resources, {bytes_per_type[t]:10} bytes')
    if '--dump' in sys.argv:
        out = Path(sys.argv[sys.argv.index('--dump') + 1])
        out.mkdir(parents=True, exist_ok=True)
        for e in b.entries:
            for i in range(4):
                blk = b.block(e, i)
                if blk:
                    (out / f'{e.type:04x}_{e.id:016x}_{i}.bin').write_bytes(blk)


if __name__ == '__main__':
    main()

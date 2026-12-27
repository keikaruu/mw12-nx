"""Extract MW12 read-only LIVE DLC to a new SD staging directory."""
import hashlib
import mmap
import os
import re
import struct
import sys
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def extract(path, out):
    check(re.fullmatch('[A-F0-9]{42}', path.name), path)
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        be = lambda x: int.from_bytes(x, 'big')
        le = lambda x: int.from_bytes(x, 'little')
        h = data[:0xb000]
        check(h[:4] == b'LIVE' and be(h[0x344:0x348]) == 2 and
              be(h[0x360:0x364]) == 0x45410961 and h[0x37b] == 1 and
              (be(h[0x340:0x344])+4095)//4096 == 11, 'unsupported STFS')
        total = be(h[0x395:0x399])
        check(28900 < total <= 170**3, 'expected three hash levels')
        title = h[0x411:0x511].decode('utf-16be').split(chr(0))[0]
        print(title, total, flush=True)

        def verified(i, digest):
            pos = (11+i)*4096
            block = data[pos:pos+4096]
            check(len(block) == 4096 and hashlib.sha1(block).digest() == digest, ('SHA1', i))
            return block

        root = verified(29071, h[0x381:0x395])
        tables = []
        for g in range((total+169)//170):
            j, k = divmod(g, 170)
            if not k:
                mid = verified(171 if not j else j*29071+1, root[24*j:24*j+20])
            tables.append(verified(0 if not g else g*171+j+1+(j>0), mid[24*k:24*k+20]))

        used = set()

        def chain(idx, count):
            for _ in range(count):
                check(idx < total and idx not in used, ('block', idx))
                used.add(idx)
                group, slot = divmod(idx, 170)
                entry = tables[group][slot*24:slot*24+24]
                yield verified(idx+1+group+(group>0)+group//170+(group>=170), entry[:20])
                idx = be(entry[21:24])
            check(not count or idx == 0xffffff, ('chain end', idx))

        dest = out/'00000002'/path.name
        dest.mkdir(parents=True)
        dirs = {65535:dest}
        files = []
        for n, table in enumerate(chain(le(h[0x37e:0x381]), le(h[0x37c:0x37e]))):
            for slot in range(64):
                e = table[slot*64:slot*64+64]
                if not e[0]:
                    break
                name = e[:e[40]&63].decode('ascii')
                check(0 < len(name) <= 40 and not re.search(r'[<>:"/\\|?*\x00-\x1f]',name)
                      and not name.endswith((' ','.')), name)
                p = dirs[be(e[50:52])]/name
                check(not os.path.isreserved(name), name)
                if e[40]&128:
                    p.mkdir()
                    dirs[n*64+slot] = p
                else:
                    files.append((p, le(e[47:50]), be(e[52:56])))
        print(len(files), 'files', flush=True)
        for p, idx, size in files:
            digest = hashlib.sha256()
            with p.open('xb') as target:
                for block in chain(idx, (size+4095)//4096):
                    part = block[:size]
                    target.write(part)
                    digest.update(part)
                    size -= len(part)
            with p.open('rb') as saved:
                check(not size and hashlib.file_digest(saved,'sha256').digest()==digest.digest(), p)
        check(len(used) == total, 'unaccounted blocks')
        for line in (dest/'PATCHINFO.CFG').read_text().splitlines()[1:]:
            check((dest/line.split(',')[0]).is_file(), line)
        mask = 0
        for off in range(0x22c,0x32c,16):
            if be(h[off+12:off+16]):
                mask |= be(h[off+8:off+12])
        header = bytearray(0x148)
        struct.pack_into('>II',header,0,1,2)
        header[8:264] = title.encode('utf-16be').ljust(256,b'\0')
        header[264:306] = path.name.encode('ascii')
        struct.pack_into('>I',header,0x140,0x45410961)
        if mask:
            header.extend(struct.pack('<I',mask))
        meta = out/'Headers'/'00000002'/(path.name+'.header')
        meta.parent.mkdir(parents=True,exist_ok=True)
        with meta.open('xb') as f:
            f.write(header)
        print('checked',len(used),'blocks',sum(x[2] for x in files),'bytes',flush=True)


if __name__ == '__main__':
    source, stage = map(Path,sys.argv[1:])
    stage.mkdir(parents=True, exist_ok=False)
    for package in sorted(source.iterdir()):
        if package.is_file():
            extract(package,stage/'switch/mw12/user/0000000000000000/45410961')

from common import *
import zlib
folder=o/'u3'
folder.mkdir(exist_ok=True)
(folder/'romfs').mkdir(exist_ok=True)
pool=(o/'shared/shaders.bin').read_bytes()
packed=zlib.compress(pool,9)
assert zlib.decompress(packed)==pool
(folder/'romfs/shaders.bin').write_bytes(packed)
print(len(pool),len(packed),flush=True)
p=folder/'shader_library.cpp'
s=(local/p.name).read_text()
i=s.index('    std::fseek(f, 0, SEEK_END);')
j=s.index('    if (!ok)',i)
s='#include <zlib.h>\n'+s[:i]+'''    data.resize(31366616);
    z_stream stream{};
    stream.next_out = data.data();
    stream.avail_out = data.size();
    int status = inflateInit(&stream);
    if (status == Z_OK) {
      std::vector<uint8_t> chunk(65536);
      while (status == Z_OK) {
        stream.avail_in = std::fread(chunk.data(), 1, chunk.size(), f);
        if (!stream.avail_in) break;
        stream.next_in = chunk.data();
        status = inflate(&stream, Z_NO_FLUSH);
        if (stream.avail_in && status == Z_OK) break;
      }
      inflateEnd(&stream);
    }
    const bool ok = status == Z_STREAM_END && stream.total_out == data.size();
    std::fclose(f);
'''+s[j:]
p.write_text(s)
run(flags('render/shader_library.cpp')+' -I'+local.as_posix()+' -I'+(src/'render').as_posix()+' -o '+(folder/'shader.o').as_posix()+' -c '+p.as_posix())
for tag,d in [('speed','ultimate'),('update','dlc-native')]:
 old=o/tag
 out=folder/tag
 out.mkdir(exist_ok=True)
 p=out/'hawaii_overrides.cpp'
 s=(o.parent/d/'native'/p.name).read_text()
 s=s[:s.index('namespace {')]+s[s.index('#if MW12_DIAGNOSTICS  // ---- diagnostics'):]
 assert 'RealImport' not in s and 'REX_HOOK_RAW(__imp__' not in s
 p.write_text(s)
 run(flags(p.name)+' -o '+(out/'hooks.o').as_posix()+' -c '+p.as_posix())
 paths=[Path(l) if not l.endswith('hawaii_overrides.cpp.obj') else out/'hooks.o' for l in (old/'objects.rsp').read_text().splitlines()]
 assert out/'hooks.o' in paths
 rsp=out/'objects.rsp'
 rsp.write_text('\n'.join(p.as_posix() for p in paths))
 tool='E:/devkitPro/devkitA64/bin/aarch64-none-elf-'
 exec((o/'modules.py').read_text().split(' print(tag,len(paths),flush=True)')[1].replace(' sp.run([tool+\'ld.exe\'',' sp.run([tool+\'ld.exe\'').replace('\n ', '\n'))

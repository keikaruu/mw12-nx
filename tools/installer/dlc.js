const dlcInput = document.getElementById('dlc');
const packs = new Map([
  ['4744C709F64182E37E509112D209582540C3920B45', ['Ultimate Speed', 'c719b4bf2918688ebab469ee82ca4ff167fe72412a21f09d3bce85e19bc486e1']],
  ['47EAB624A5D2D6D8415E0A639EE349608C05C5A945', ['Multiplayer Update 2', '9e0863cd7c60bb9a677738637bd0d8622f8e9c7410ac8ce1bb7a6ea741905a80']],
]);
const contentRoot = 'switch/mw12/user/0000000000000000/45410961/';

// Read only the single-copy, three-level LIVE layout used by these two packages.
// Keep file data as slices so a multi-gigabyte package need not fit in RAM.
async function unpackDlc(file, id) {
  const [title, hash] = packs.get(id);
  report('Reading ' + title + '...');
  function check(ok) {
    if (!ok) throw Error('Invalid or incomplete ' + title + ' package. Select the original Xbox 360 LIVE file.');
  }
  const bytes = async (start, length) => {
    check(start >= 0 && start + length <= file.size);
    return new Uint8Array(await file.slice(start, start + length).arrayBuffer());
  };
  const h = await bytes(0, 0xb000);
  const v = new DataView(h.buffer);
  const total = v.getUint32(0x395);
  check(v.getUint32(0) === 0x4c495645 && v.getUint32(0x344) === 2 &&
    v.getUint32(0x360) === 0x45410961 && h[0x37b] === 1 &&
    Math.ceil(v.getUint32(0x340) / 4096) === 11 &&
    total > 28900 && total <= 170 ** 3 && total * 4096 <= file.size);
  const le24 = (b, i) => b[i] | b[i+1] << 8 | b[i+2] << 16;
  const tables = new Map(), used = new Uint8Array(total);
  let count = 0;
  async function chain(index, size) {
    const parts = [];
    let start = 0, end = 0;
    for (let left = size; left > 0; left -= 4096) {
      check(index < total && !used[index]);
      used[index] = 1;
      count++;
      const g = Math.floor(index / 170), j = Math.floor(g / 170);
      const table = 11 + (g ? g * 171 + j + 1 + Number(j > 0) : 0);
      if (!tables.has(g)) tables.set(g, await bytes(table * 4096, 4096));
      const t = tables.get(g), offset = (index % 170) * 24 + 21;
      const pos = (table + 1 + index % 170) * 4096;
      if (pos !== end) {
        if (end) parts.push(file.slice(start, end));
        start = pos;
      }
      end = pos + Math.min(left, 4096);
      check(end <= file.size);
      index = t[offset] * 65536 + t[offset+1] * 256 + t[offset+2];
    }
    check(!size || index === 0xffffff);
    if (end) parts.push(file.slice(start, end));
    return new Blob(parts);
  }
  const blocks = v.getUint16(0x37c, true);
  check(blocks > 0 && blocks <= 1024);
  const entries = new Uint8Array(await (await chain(le24(h, 0x37e), blocks * 4096)).arrayBuffer());
  const base = contentRoot + '00000002/' + id + '/';
  const dirs = new Map([[65535, '']]), names = new Set(), files = [];
  for (let i = 0; i < entries.length; i += 64) {
    if (!entries[i]) continue;
    const e = entries.subarray(i, i + 64), len = e[40] & 63;
    const view = new DataView(entries.buffer, i, 64);
    const parent = dirs.get(view.getUint16(50));
    check(parent !== undefined && len && len <= 40);
    const name = String.fromCharCode(...e.subarray(0, len));
    check(!/[^ -~]|[<>:"/\\|?*]|[. ]$|^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\.|$)/i.test(name));
    const path = parent + name;
    check(path.length < 240 && !names.has(path.toUpperCase()));
    names.add(path.toUpperCase());
    if (e[40] & 128) dirs.set(i / 64, path + '/');
    else files.push({path: base + path, blob: await chain(le24(e, 47), view.getUint32(52))});
  }
  const dll = files.find(f => f.path === base + 'HAWAII.XEX.DLL');
  check(count === total && dll && dll.blob.size <= 32 * 1024 * 1024 &&
    await sha256(await dll.blob.arrayBuffer()) === hash);
  let mask = 0;
  for (let i = 0x22c; i < 0x32c; i += 16) if (v.getUint32(i+12)) mask |= v.getUint32(i+8);
  const header = new Uint8Array(mask ? 332 : 328), meta = new DataView(header.buffer);
  meta.setUint32(0, 1);
  meta.setUint32(4, 2);
  for (let i = 0; i < 256 && v.getUint16(0x411+i); i += 2)
    meta.setUint16(8+i, v.getUint16(0x411+i));
  header.set(new TextEncoder().encode(id), 264);
  meta.setUint32(320, 0x45410961);
  if (mask) meta.setUint32(328, mask, true);
  files.push({path: contentRoot + 'Headers/00000002/' + id + '.header', blob: new Blob([header])});
  return files;
}

async function selectedDlc() {
  const seen = new Set(), files = [];
  for (const file of dlcInput.files) {
    const id = file.name.toUpperCase();
    if (!packs.has(id)) throw Error('Unsupported DLC. Choose the original 42-character Ultimate Speed or Multiplayer Update 2 file.');
    if (seen.has(id)) throw Error('Duplicate DLC package.');
    seen.add(id);
    for (const item of await unpackDlc(file, id)) files.push(item);
  }
  return files;
}

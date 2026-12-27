"""Build the offline installer from the universal release ZIP."""
from pathlib import Path
import base64
import gzip
import sys
import zipfile

root = Path(__file__).parent
page = (root / 'index.template.html').read_text(encoding='utf8')
page = page.replace('{{dlc}}', (root / 'dlc.js').read_text(encoding='utf8'))
with zipfile.ZipFile(sys.argv[1]) as archive:
    for key in ('nro', 'toml'):
        data = archive.read('switch/mw12/mw12.' + key)
        if key == 'nro':
            data = gzip.compress(data, compresslevel=5, mtime=0)
        encoded = base64.b64encode(data).decode('ascii')
        marker = '{{' + key + '}}'
        assert page.count(marker) == 1
        page = page.replace(marker, f'<script id="asset-{key}" type="application/octet-stream">{encoded}</script>')
Path(sys.argv[2]).write_bytes(page.encode('utf8'))

"""Triage tracked files or a standalone source tree for publication."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

GAME_EXTENSIONS = re.compile(
    r'\.(bndl|xex|xbe|iso|xcp|bin|spv|dds|raw|xma|wav|vp6|bik|bnk|nro|nso|nsp|xci|elf|'
    r'dll|exe|so|a|o|obj|pyc|log|rdc|zip|7z|rar|tar|gz|keys)$', re.I
)
DERIVED_PATHS = re.compile(
    r'(^|/)(generated/(?!rexglue\.cmake$)|overrides/|shaders_v\d|containers/|spirv/|'
    r'game_root/|game-data/|extracted/|__pycache__/|out/|build/)', re.I
)
SECRETS = re.compile(
    r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|'
    r'\b(?:api[_-]?key|token)\s*=\s*["\'][^"\']{16,}["\']|\bgh[pousr]_[A-Za-z0-9]{30,}\b',
    re.I,
)
PERSONAL = re.compile(r'[A-Z]:[\\/]+Users[\\/]+\w+|privaterelay\.appleid\.com', re.I)
LARGE_BYTES = 5 * 1024 * 1024
MAGIC = (b'XEX2', b'XEX1', b'MW12SHDR', b'\x7fELF', b'\x03\x02\x23\x07', b'PK\x03\x04')
IS_JUNCTION = getattr(os.path, 'isjunction', lambda path: False)


def git(*args):
    return subprocess.check_output(['git', *args])


def risky(path):
    return GAME_EXTENSIONS.search(path) or DERIVED_PATHS.search(path)


def check_file(root, name):
    path = root / name
    if path.is_symlink() or IS_JUNCTION(path):
        yield f'link: {name}'
        return
    if risky(name):
        yield f'local artifact path: {name}'
    size = path.stat().st_size
    if size > LARGE_BYTES:
        yield f'large file ({size} bytes): {name}'
        return
    data = path.read_bytes()
    if (data.startswith(MAGIC) or data[0x8001:0x8006] == b'CD001'
            or data[0x10000:0x10014] == b'MICROSOFT*XBOX*MEDIA' or b'\x00' in data):
        yield f'binary content: {name}'
        return
    contents = data.decode('utf-8', errors='replace')
    for pattern, label in ((SECRETS, 'possible secret'), (PERSONAL, 'personal path')):
        match = pattern.search(contents)
        if match:
            line = contents.count('\n', 0, match.start()) + 1
            yield f'{label}: {name}:{line}'


def tree_files(root):
    for directory, dirs, names in os.walk(root, followlinks=False):
        for folder in dirs[:]:
            path = Path(directory, folder)
            if folder == '.git' or path.is_symlink() or IS_JUNCTION(path):
                dirs.remove(folder)
                yield path.relative_to(root).as_posix()
        yield from (Path(directory, name).relative_to(root).as_posix() for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--tree', type=Path, help='scan a standalone source snapshot, including untracked files')
    mode.add_argument('--history', action='store_true', help='also triage paths reachable from all refs')
    args = parser.parse_args()
    findings = []
    try:
        if args.tree:
            root = args.tree.resolve(strict=True)
            if not root.is_dir():
                raise ValueError(f'not a directory: {root}')
            files = sorted(tree_files(root))
        else:
            root = Path(os.fsdecode(git('rev-parse', '--show-toplevel').strip()))
            records = git('-C', str(root), 'ls-files', '-z', '--stage').split(b'\0')
            files = []
            for record in filter(None, records):
                header, name = record.split(b'\t', 1)
                if header.startswith(b'160000 '):
                    print(f'Submodule requires separate review: {os.fsdecode(name)}')
                else:
                    files.append(os.fsdecode(name))
        for name in files:
            if args.tree and Path(name).name == '.git':
                findings.append(f'Git metadata in snapshot: {name}')
                continue
            findings.extend(check_file(root, name))
        if args.history:
            paths = git('-C', str(root), 'log', '--all', '--full-history', '--name-only', '-z',
                        '--format=').split(b'\0')
            for name in sorted({os.fsdecode(path.lstrip(b'\n')) for path in paths}):
                if name and risky(name) and name not in files:
                    findings.append(f'historical artifact path: {name}')
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f'Audit incomplete: {error}\n')
    for finding in findings:
        print(finding)
    print(f'{len(findings)} findings across {len(files)} files and selected history scope')
    return 1 if findings else 0


if __name__ == '__main__':
    sys.exit(main())

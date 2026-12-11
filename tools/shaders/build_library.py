"""Build the Switch shader library locally from an extracted Xbox 360 copy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
DISC_FILES = {
    'DEFAULT.XEX': '81806b65e1ca4a6891cb9c063428f7b205f56715d763897dd8ad082f8649851e',
    'HAWAII.XEX.DLL': '3b6d80ac90422fd6c459cb89550e60bb9de1e5f628d4f494a81c605ba045e1d8',
    'SHADERS.BNDL': '26d019e460036c8c007b4bb691d9056e1f5e857a65973bca47e2d21f208ad6b1',
}
IMAGE_SIZE = 0xCF0000


def check_disc(root):
    files = {path.name.upper(): path for path in root.iterdir() if path.is_file()}
    for name, expected in DISC_FILES.items():
        if name not in files:
            raise ValueError(f'{name} is missing from {root}')
        with files[name].open('rb') as source:
            actual = hashlib.file_digest(source, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'{name} does not match the supported Xbox 360 build (SHA-256 {actual})')
    return files['SHADERS.BNDL']


def dump_image(exe, game, work):
    image = work / 'hawaii_image.bin'
    env = os.environ.copy()
    for name in ('MW12_DUMP_BASE', 'MW12_DUMP_SIZE'):
        env.pop(name, None)
    env['MW12_DUMP_IMAGE'] = str(image)
    command = [
        str(exe), f'--game_data_root={game}', f'--user_data_root={work / "user"}',
        f'--cache_root={work / "cache"}', f'--log_file={work / "pc.log"}',
        '--gpu_plugin=xenos', '--gpu_backend=d3d12',
    ]
    with subprocess.Popen(command, cwd=exe.parent, env=env) as process:
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if image.is_file() and image.stat().st_size == IMAGE_SIZE:
                    return image
                if process.poll() is not None:
                    break
                time.sleep(0.25)
            raise ValueError(f'PC build did not produce the image. See {work / "pc.log"}')
        finally:
            if process.poll() is None:
                process.terminate()


def run_script(name, *args):
    subprocess.run([sys.executable, '-B', HERE / name, *args], check=True)


def compile_shader(dxc, source, target, profile):
    result = subprocess.run(
        [dxc, '-spirv', '-T', profile, '-E', 'main', '-HV', '2021',
         '-fspv-target-env=vulkan1.2', '-fvk-use-dx-layout', '-Fo', target, source],
        capture_output=True, text=True, errors='replace',
    )
    return source.name, result.returncode, result.stdout + result.stderr


def build(args, work, bundle):
    image = args.image or dump_image(args.pc_exe, args.game_root, work)
    if image.stat().st_size != IMAGE_SIZE:
        raise ValueError('Expected a complete 0xCF0000-byte loaded Hawaii image')
    containers, hlsl, spirv = (work / name for name in ('containers', 'hlsl', 'spirv'))
    spirv.mkdir()
    run_script('extract_mw12.py', bundle, containers)
    run_script('scan_image.py', image, containers)
    if not any(containers.glob('x[vp]_*.bin')):
        raise ValueError('No executable shaders found. Supply the loaded Hawaii image.')
    with (work / 'hlsl.log').open('w', encoding='utf-8') as log:
        subprocess.run([args.translator, containers, hlsl, HERE / 'shader_common.h'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    run_script('make_shadow_gather.py', work)
    run_script('make_fxaa_override.py', work)

    shaders = sorted(hlsl.glob('*.hlsl')) + sorted((HERE / 'internal').glob('iv_*.hlsl'))

    def compile_one(shader):
        override = work / 'overrides' / shader.name
        profile = 'ps_6_6' if shader.name.startswith(('p_', 'xp_')) else 'vs_6_6'
        return compile_shader(args.dxc, override if override.is_file() else shader,
                              spirv / (shader.stem + '.spv'), profile)

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor, (work / 'dxc.log').open(
        'w', encoding='utf-8'
    ) as log:
        for name, code, diagnostics in executor.map(compile_one, shaders):
            if code:
                failed.append(name)
            if diagnostics:
                log.write(f'{name} ({code})\n{diagnostics}\n')
    if failed:
        raise ValueError(f'DXC failed for {len(failed)} shaders. See {work / "dxc.log"}')
    output = work / 'mw12_shaders.bin'
    run_script('pack_library.py', work, output)
    # Copy to the destination filesystem first; install only the complete file.
    with tempfile.NamedTemporaryFile(dir=args.output_dir, delete=False) as pending:
        pending_path = Path(pending.name)
    try:
        shutil.copyfile(output, pending_path)
        pending_path.replace(args.output_dir / output.name)
    finally:
        pending_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game_root', type=lambda path: Path(path).resolve())
    parser.add_argument('output_dir', type=lambda path: Path(path).resolve())
    image = parser.add_mutually_exclusive_group(required=True)
    image.add_argument('--pc-exe', type=lambda path: Path(path).resolve())
    image.add_argument('--image', type=lambda path: Path(path).resolve())
    parser.add_argument('--translator', type=lambda path: Path(path).resolve(),
                        default=HERE / 'out' / 'mw12_hlsl.exe')
    parser.add_argument('--dxc', default=shutil.which('dxc'))
    parser.add_argument('--jobs', type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if not args.dxc:
        parser.error('pass --dxc or add DXC to PATH')
    try:
        bundle = check_disc(args.game_root)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='mw12-shaders-'))
        try:
            build(args, work, bundle)
        except (OSError, ValueError, subprocess.SubprocessError):
            print(f'Build files and logs kept at {work}', file=sys.stderr)
            raise
        shutil.rmtree(work)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')
    print(args.output_dir / 'mw12_shaders.bin')


if __name__ == '__main__':
    main()

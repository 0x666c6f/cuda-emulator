"""Run only kv_rows_by_sector from a pinned, read-only consumer kernel."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SHA256 = '2fcc8e8fa2f8f276ef98c923613849ead1adb2d69bd64004c153315e89fb008a'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel', type=Path, help='path to k11_dsa.cu')
    parser.add_argument('--package', type=Path, help='installed emulator prefix')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    source = args.kernel.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise SystemExit('wrong k11_dsa.cu digest')
    body = b''.join(source.splitlines(keepends=True)[1405:1427])
    if not body.startswith(b'__device__ __forceinline__ void kv_rows_by_sector(') or not body.endswith(b'\n}\n'):
        raise SystemExit('wrong sector function boundaries')
    inc = ROOT / 'emu'
    link = [inc / 'cuda_emu.cpp', inc / 'api.cpp']
    if args.package:
        inc = args.package / 'include/sparkplug-cuda-emulator'
        link = list(args.package.glob('lib*/libsparkplug_cuda_sim.a'))
        if len(link) != 1:
            raise SystemExit('expected one installed emulator library')
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / 'sector'
        (Path(work) / 'kv_rows_by_sector.inc').write_bytes(body)
        subprocess.run(['g++', '-std=c++17', '-O0' if args.debug else '-O3', '-ffp-contract=off',
                        '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
                        '-I', work, '-I', inc, '-I', inc / 'include', Path(__file__).with_name('sector.cpp'),
                        *link, '-o', binary], check=True)
        subprocess.run([binary], check=True, timeout=30)


if __name__ == '__main__':
    main()

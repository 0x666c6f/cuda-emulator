# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 pitched readback statuses and host bytes with the installed package."""
import argparse
import base64
import hashlib
import lzma
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile


def need(ok, message):
    if not ok:
        raise SystemExit(message)


def parse_status(text):
    rows = []
    for line in text.splitlines():
        case, status, changed, size = line.split()
        rows.append((case, int(status), int(changed), int(size)))
    return rows


def replay(executable, work):
    snapshot = work / executable.name
    status = sp.check_output([str(executable), str(snapshot)], text=True, timeout=60)
    return parse_status(status), snapshot.read_bytes()


def compare(expected_rows, expected_bytes, rows, host_bytes, inject_fault=False):
    need(len(rows) == len(expected_rows), f'expected {len(expected_rows)} rows, got {len(rows)}')
    need(len(host_bytes) == len(expected_bytes),
         f'expected {len(expected_bytes)} host bytes, got {len(host_bytes)}')
    offset = 0
    faults = 0
    for (case, status, changed, size), row in zip(expected_rows, rows):
        fault = inject_fault and status != 0
        need(row == (case, status, changed + fault, size),
             f'{case}: expected status={status}, changed={changed + fault}, size={size}, got {row}')
        expected = bytearray(expected_bytes[offset:offset + size])
        if fault:
            expected[64] ^= 1  # First byte after the leading guard.
            faults += 1
        actual = host_bytes[offset:offset + size]
        if actual != expected:
            index = next(i for i, (left, right) in enumerate(zip(expected, actual)) if left != right)
            raise SystemExit(f'{case}: host byte {index}: expected {expected[index]:#04x}, '
                             f'got {actual[index]:#04x}')
        offset += size
    return faults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', nargs='?', type=Path)
    parser.add_argument('build_config', nargs='?', default='')
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--config', default='')
    args = parser.parse_args()
    if bool(args.build_dir) == bool(args.prefix):
        parser.error('specify a build directory or --prefix')
    config = args.config or args.build_config or 'Release'

    here = Path(__file__).resolve().parent
    captures = here / 'captures'
    expected_rows = parse_status((captures / 'job372_status.txt').read_text())
    expected_bytes = lzma.decompress(base64.b64decode((captures / 'job567_host.bin.xz.b64').read_bytes()))
    digest = (captures / 'job567_host.sha256').read_text().strip()
    need(len(expected_rows) == 20 and sum(row[3] for row in expected_rows) == 55850,
         'unexpected job 372 status manifest')
    need(len(expected_bytes) == 55850 and hashlib.sha256(expected_bytes).hexdigest() == digest,
         'job 567 host snapshot digest mismatch')

    with tempfile.TemporaryDirectory(prefix='surface-array-readback-invalid-') as tmp:
        work = Path(tmp)
        if args.prefix:
            prefix = args.prefix.resolve()
        else:
            initial = work / 'install'
            prefix = work / 'relocated'
            install_config = ['--config', args.build_config] if args.build_config else []
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(initial),
                    *install_config], check=True, stdout=sp.DEVNULL)
            shutil.move(initial, prefix)
            sp.run(['python3', '-IB', str(here.parents[1] / 'tools' / 'check_core.py'),
                    '--package', str(prefix)], check=True)

        consumer_build = work / 'consumer-build'
        launcher = os.environ.get('SCCACHE')
        cache_args = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}'] if launcher else []
        sp.run(['cmake', '-S', str(here / 'consumer'), '-B', str(consumer_build),
                f'-DCMAKE_BUILD_TYPE={config}', f'-DCMAKE_PREFIX_PATH={prefix}', *cache_args],
               check=True, stdout=sp.DEVNULL)
        sp.run(['cmake', '--build', str(consumer_build), '--parallel', '4'],
               check=True, stdout=sp.DEVNULL)

        compare(expected_rows, expected_bytes, *replay(consumer_build / 'job372_consumer', work))
        faults = compare(expected_rows, expected_bytes,
                         *replay(consumer_build / 'job372_write_on_reject', work), inject_fault=True)
        need(faults == 16, f'expected 16 rejected-case mutations, saw {faults}')
        print(f'{config}: 20/20 job 372 statuses and 55,850/55,850 GB10 bytes match '
              f'(SHA-256 {digest[:16]}); caught {faults}/16 write-on-rejection faults')


if __name__ == '__main__':
    main()

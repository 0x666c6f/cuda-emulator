# SPDX-License-Identifier: Apache-2.0
"""Standalone installed-consumer replay of the CUDA 13.5 surface-object lifecycle contract
(GB10 job 527) across all 35 valid array cases (7 layouts x 5 widths).

Verifies exact statuses, defined descriptor fields, and 34,658 surface write/read bytes,
requires both wrong-descriptor and wrong-write controls to fail, and tracks sentinel-filled
descriptor padding separately from defined fields.

Usage:
  python3 -IB check.py <CMAKE_BINARY_DIR> [CONFIG]
  python3 -IB check.py --prefix <INSTALLED_PREFIX> [--config Debug|Release]
"""
from pathlib import Path
import argparse
import base64
import hashlib
import lzma
import os
import resource
import subprocess as sp
import sys
import tempfile


def need(ok, msg):
    if not ok:
        raise SystemExit(msg)


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    ap = argparse.ArgumentParser()
    ap.add_argument('build_dir', nargs='?', type=Path)
    ap.add_argument('build_config', nargs='?', default='')
    ap.add_argument('--prefix', type=Path)
    ap.add_argument('--config', default='')
    args = ap.parse_args()
    if bool(args.build_dir) == bool(args.prefix):
        sys.exit('usage: check.py <CMAKE_BINARY_DIR> [CONFIG] | --prefix <INSTALLED_PREFIX> [--config CONFIG]')

    cfg = (args.config or args.build_config or 'Release').strip() or 'Release'
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    caps = here / 'captures'

    want_status = (caps / 'job527_status.txt').read_text()
    want_rows = want_status.strip().splitlines()
    want_bytes = lzma.decompress(base64.b64decode((caps / 'job527_bytes.bin.xz.b64').read_text()))
    want_sha = (caps / 'job527_bytes.sha256').read_text().split()[0]
    need(len(want_rows) == 35 and len(want_bytes) == 34658 and sha256_hex(want_bytes) == want_sha,
         'retained job 527 capture manifest mismatch')

    # Verify separate sentinel-padding record (tracked separately from defined fields).
    pad_lines = (caps / 'job527_padding.txt').read_text().strip().splitlines()
    need(len(pad_lines) == 35 and all('sizeof=144 gap_zero=4 gap_sent=0 tail_zero=128 tail_sent=0' in l for l in pad_lines),
         'retained job 527 padding record mismatch')

    launcher_args = []
    if os.environ.get('SCCACHE'):
        launcher_args = [
            f'-DCMAKE_C_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
            f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
        ]

    with tempfile.TemporaryDirectory(prefix='surface-object-lifecycle-') as tmp:
        work = Path(tmp)
        if args.prefix:
            prefix = args.prefix.resolve()
        else:
            prefix = work / 'install'
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(prefix)],
                   check=True, stdout=sp.DEVNULL)
            roster = sp.run(['python3', '-IB', str(root / 'tools' / 'check_core.py'), '--package', str(prefix)],
                            capture_output=True, text=True, check=True)
            print(f'Installed package roster ({cfg}): {roster.stdout.strip()}')

        cbld = work / 'consumer-build'
        sp.run([
            'cmake', '-S', str(here / 'consumer'), '-B', str(cbld),
            f'-DCMAKE_BUILD_TYPE={cfg}',
            f'-DCMAKE_PREFIX_PATH={prefix}',
            *launcher_args,
        ], check=True, stdout=sp.DEVNULL)
        sp.run(['cmake', '--build', str(cbld), '--parallel', '4'], check=True, stdout=sp.DEVNULL)

        # 1. Clean lifecycle contract replay against GB10 job 527.
        st_p, by_p = work / 'status.txt', work / 'bytes.bin'
        sp.run([str(cbld / 'cpu_fixture'), str(st_p), str(by_p)], check=True, timeout=60)
        got_status = st_p.read_text()
        got_bytes = by_p.read_bytes()
        need(got_status == want_status, 'lifecycle status/descriptor mismatch vs GB10 job 527')
        need(got_bytes == want_bytes and sha256_hex(got_bytes) == want_sha,
             'lifecycle surface write/read byte mismatch vs GB10 job 527')

        # 2. Wrong-descriptor control must fail on all 35 cases.
        bd_st, bd_by = work / 'bd_st.txt', work / 'bd_by.bin'
        sp.run([str(cbld / 'cpu_bad_desc'), str(bd_st), str(bd_by)], check=True, timeout=60)
        bd_diffs = sum(1 for a, b in zip(want_rows, bd_st.read_text().strip().splitlines()) if a != b)
        need(bd_diffs == 35, f'wrong-descriptor control caught only {bd_diffs}/35 cases')

        # 3. Wrong-write control (1-bit flip) must fail byte comparison.
        bw_st, bw_by = work / 'bw_st.txt', work / 'bw_by.bin'
        sp.run([str(cbld / 'cpu_bad_write'), str(bw_st), str(bw_by)], check=True, timeout=60)
        bw_raw = bw_by.read_bytes()
        need(bw_raw != want_bytes and sha256_hex(bw_raw) != want_sha,
             'wrong-write control went undetected')

        print(f'PASS ({cfg}): 35/35 statuses & defined descriptor fields exact, '
              f'34,658/34,658 B exact vs GB10 job 527 (sha256={want_sha[:16]}...); '
              f'wrong-descriptor (35/35) and wrong-write controls caught; '
              f'padding tracked separately (35/35 zeroed)')


if __name__ == '__main__':
    main()

# SPDX-License-Identifier: Apache-2.0
"""Standalone installed-consumer replay of retained GB10 job 462 (20 invalid and zero-extent
device-to-device array-copy cases) verified against a clean relocated install.

Usage:
  python3 -IB check.py <CMAKE_BINARY_DIR> [CONFIG]
  python3 -IB check.py --prefix <INSTALLED_PREFIX> [--config Debug|Release]
"""
from pathlib import Path
import argparse
import hashlib
import os
import resource
import shutil
import subprocess as sp
import sys
import tempfile


def need(ok, msg):
    if not ok:
        raise SystemExit(msg)


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def parse(text):
    rows = []
    for line in text.strip().splitlines():
        cid, err, sw, dw = line.split()
        rows.append((cid, int(err), int(sw), int(dw)))
    return rows


def diff_rows(want, got):
    diffs = []
    for (wid, werr, wsw, wdw), (gid, gerr, gsw, gdw) in zip(want, got):
        need(wid == gid, f'case mismatch {wid} vs {gid}')
        if (werr, wsw, wdw) != (gerr, gsw, gdw):
            diffs.append((wid, (werr, wsw, wdw), (gerr, gsw, gdw)))
    return diffs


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
    cap = here / 'captures'

    raw = (cap / 'job462_d2d_invalid.txt').read_bytes()
    want_sha = (cap / 'job462_d2d_invalid.sha256').read_text().split()[0]
    need(sha256_hex(raw) == want_sha, 'retained job 462 manifest mismatch')
    gb10_rows = parse(raw.decode())
    need(len(gb10_rows) == 20, f'expected 20 job 462 rows, got {len(gb10_rows)}')

    launcher_args = []
    if os.environ.get('SCCACHE'):
        launcher_args = [
            f'-DCMAKE_C_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
            f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
        ]

    with tempfile.TemporaryDirectory(prefix='surface-array-d2d-invalid-') as tmp:
        work = Path(tmp)
        if args.prefix:
            prefix = args.prefix.resolve()
        else:
            orig_prefix = work / 'install-orig'
            prefix = work / 'relocated' / 'pkg-prefix'
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(orig_prefix)],
                   check=True, stdout=sp.DEVNULL)
            prefix.parent.mkdir(parents=True)
            shutil.move(str(orig_prefix), str(prefix))
            need(not orig_prefix.exists() and prefix.is_dir(), 'relocation failed')
            roster = sp.run(['python3', '-IB', str(root / 'tools' / 'check_core.py'), '--package', str(prefix)],
                            capture_output=True, text=True, check=True)
            print(f'Relocated install roster ({cfg}): {roster.stdout.strip()}')

        cbld = work / 'consumer-build'
        sp.run([
            'cmake', '-S', str(here / 'consumer'), '-B', str(cbld),
            f'-DCMAKE_BUILD_TYPE={cfg}',
            f'-DCMAKE_PREFIX_PATH={prefix}',
            *launcher_args,
        ], check=True, stdout=sp.DEVNULL)
        sp.run(['cmake', '--build', str(cbld), '--parallel', '4'], check=True, stdout=sp.DEVNULL)

        # 1. Clean replay against retained GB10 job 462 (20 statuses + both array snapshots).
        got_rows = parse(sp.check_output([str(cbld / 'job462_consumer')], text=True, timeout=60))
        diffs = diff_rows(gb10_rows, got_rows)
        need(not diffs, f'relocated consumer diverged from job 462: {diffs}')

        # 2. Write-on-rejection control must be caught in all 16 rejected cases (dst_writes=1 != 0).
        bad_rows = parse(sp.check_output([str(cbld / 'job462_write_on_reject')], text=True, timeout=60))
        bad_diffs = diff_rows(gb10_rows, bad_rows)
        need(len(bad_diffs) == 16 and all(d[1][2] == 0 and d[2][2] == 1 for d in bad_diffs),
             f'write-on-reject control unexpected: {bad_diffs}')

        print(f'PASS ({cfg}, relocated): 20/20 job 462 statuses & both array snapshots exact '
              f'(sha256={want_sha[:16]}...); write-on-rejection control caught in 16/16 rejected cases')


if __name__ == '__main__':
    main()

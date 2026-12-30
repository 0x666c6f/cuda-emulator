# SPDX-License-Identifier: Apache-2.0
"""Standalone installed-consumer replay verifying H2D upload, D2H readback, and D2D
array-to-array copy interoperability with public surface APIs against retained GB10 captures.

Usage:
  python3 -IB check.py <CMAKE_BINARY_DIR>
  python3 -IB check.py --prefix <INSTALLED_PREFIX>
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


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    return min(len(a), len(b)), None, None


def load_capture(b64_path, sha_path, want_len, label):
    data = lzma.decompress(base64.b64decode(b64_path.read_text()))
    want_sha = sha_path.read_text().split()[0]
    need(len(data) == want_len and sha256_hex(data) == want_sha,
         f'{label} retained capture manifest mismatch')
    return data, want_sha


def main():
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    ap = argparse.ArgumentParser()
    ap.add_argument('build_dir', nargs='?', type=Path)
    ap.add_argument('--prefix', type=Path)
    args = ap.parse_args()
    if bool(args.build_dir) == bool(args.prefix):
        sys.exit('usage: check.py <CMAKE_BINARY_DIR> | --prefix <INSTALLED_PREFIX>')

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    caps = here / 'captures'

    h2d_want_st = (caps / 'job383_h2d_status.txt').read_text()
    h2d_want_by, h2d_sha = load_capture(
        caps / 'job383_h2d.bin.xz.b64', caps / 'job383_h2d.sha256', 34658, 'job 383 H2D')

    d2h_want_by, d2h_sha = load_capture(
        caps / 'job367_d2h.bin.xz.b64', caps / 'job367_d2h.sha256', 55157, 'job 367 D2H')

    d2d_want_st = (caps / 'job415_d2d_status.txt').read_text()
    d2d_want_by, d2d_sha = load_capture(
        caps / 'job415_d2d.bin.xz.b64', caps / 'job415_d2d.sha256', 34658, 'job 415 D2D')

    launcher_args = []
    if os.environ.get('SCCACHE'):
        launcher_args = [
            f'-DCMAKE_C_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
            f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
        ]

    with tempfile.TemporaryDirectory(prefix='surface-array-interop-') as tmp:
        work = Path(tmp)
        if args.prefix:
            prefix = args.prefix.resolve()
        else:
            prefix = work / 'install'
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(prefix)],
                   check=True, stdout=sp.DEVNULL)
            roster = sp.run(['python3', '-IB', str(root / 'tools' / 'check_core.py'), '--package', str(prefix)],
                            capture_output=True, text=True, check=True)
            print(f'Installed package roster: {roster.stdout.strip()}')

        cbld = work / 'consumer-build'
        sp.run([
            'cmake', '-S', str(here / 'consumer'), '-B', str(cbld),
            '-DCMAKE_BUILD_TYPE=Release',
            f'-DCMAKE_PREFIX_PATH={prefix}',
            *launcher_args,
        ], check=True, stdout=sp.DEVNULL)
        sp.run(['cmake', '--build', str(cbld), '--parallel', '4'], check=True, stdout=sp.DEVNULL)

        # 1. H2D upload -> surface readback (GB10 job 383 + src_pitch - 1 control).
        h2d_st, h2d_by = work / 'h2d_st.txt', work / 'h2d_by.bin'
        sp.run([str(cbld / 'h2d_public'), str(h2d_st), str(h2d_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        got_h2d = h2d_by.read_bytes()
        need(h2d_st.read_text() == h2d_want_st and got_h2d == h2d_want_by and sha256_hex(got_h2d) == h2d_sha,
             'H2D job 383 mismatch')
        fh2d_st, fh2d_by = work / 'fh2d_st.txt', work / 'fh2d_by.bin'
        sp.run([str(cbld / 'h2d_bad_pitch'), str(fh2d_st), str(fh2d_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        fh2d_raw = fh2d_by.read_bytes()
        need(fh2d_raw != h2d_want_by, 'H2D src_pitch-1 control went undetected')
        p1, g1, f1 = first_diff(h2d_want_by, fh2d_raw)
        print(f'H2D (job 383): 35/35 statuses, 34,658/34,658 B exact (sha256={h2d_sha[:16]}...); '
              f'src_pitch-1 caught at byte {p1} (0x{g1:02x} vs 0x{f1:02x})')

        # 2. Surface write (both paths) -> D2H pitched readback (GB10 job 367 + dst_pitch - 1 control).
        d2h_st, d2h_by = work / 'd2h_st.txt', work / 'd2h_by.bin'
        sp.run([str(cbld / 'd2h_public'), str(d2h_st), str(d2h_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        d2h_rows = [l.split() for l in d2h_st.read_text().strip().splitlines()]
        got_d2h = d2h_by.read_bytes()
        need(len(d2h_rows) == 35 and all(int(r[2]) == 0 for r in d2h_rows)
             and got_d2h == d2h_want_by and sha256_hex(got_d2h) == d2h_sha,
             'D2H job 367 mismatch')
        fd2h_st, fd2h_by = work / 'fd2h_st.txt', work / 'fd2h_by.bin'
        sp.run([str(cbld / 'd2h_bad_pitch'), str(fd2h_st), str(fd2h_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        fd2h_raw = fd2h_by.read_bytes()
        need(fd2h_raw != d2h_want_by, 'D2H dst_pitch-1 control went undetected')
        p2, g2, f2 = first_diff(d2h_want_by, fd2h_raw)
        print(f'D2H (job 367): 35/35 statuses, 55,157/55,157 B exact (sha256={d2h_sha[:16]}...); '
              f'dst_pitch-1 caught at byte {p2} (0x{g2:02x} vs 0x{f2:02x})')

        # 3. D2D array-to-array copy -> surface readback (GB10 job 415 + srcPos.x + 1 control).
        d2d_st, d2d_by = work / 'd2d_st.txt', work / 'd2d_by.bin'
        sp.run([str(cbld / 'd2d_public'), str(d2d_st), str(d2d_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        got_d2d = d2d_by.read_bytes()
        need(d2d_st.read_text() == d2d_want_st and got_d2d == d2d_want_by and sha256_hex(got_d2d) == d2d_sha,
             'D2D job 415 mismatch')
        fd2d_st, fd2d_by = work / 'fd2d_st.txt', work / 'fd2d_by.bin'
        sp.run([str(cbld / 'd2d_bad_offset'), str(fd2d_st), str(fd2d_by)], check=True, stdout=sp.DEVNULL, timeout=60)
        fd2d_raw = fd2d_by.read_bytes()
        need(fd2d_raw != d2d_want_by, 'D2D srcPos.x+1 control went undetected')
        p3, g3, f3 = first_diff(d2d_want_by, fd2d_raw)
        print(f'D2D (job 415): 35/35 statuses, 34,658/34,658 B exact (sha256={d2d_sha[:16]}...); '
              f'srcPos.x+1 caught at byte {p3} (0x{g3:02x} vs 0x{f3:02x})')

        print('PASS: 105/105 valid cases, 124,473/124,473 bytes exact, 3/3 stride/offset controls caught')


if __name__ == '__main__':
    main()

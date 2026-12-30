# SPDX-License-Identifier: Apache-2.0
"""Standalone installed-consumer reference for GB10 job 534 (surface-capable array flags and
channel descriptors) verified against a clean relocated install.

Usage:
  python3 -IB check.py <CMAKE_BINARY_DIR> [CONFIG]
  python3 -IB check.py --prefix <INSTALLED_PREFIX> [--config Debug|Release]
"""
from pathlib import Path
import argparse
import os
import resource
import shutil
import subprocess as sp
import sys
import tempfile


def need(ok, msg):
    if not ok:
        raise SystemExit(msg)


def main():
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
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
    gb10_lines = (here / 'captures' / 'job534_matrix.txt').read_text().strip().splitlines()
    need(len(gb10_lines) == 41, f'expected 41 job 534 rows, got {len(gb10_lines)}')
    gb10_agreed = [l for l in gb10_lines if not l.startswith('nosurf_')]
    gb10_flagless = [l for l in gb10_lines if l.startswith('nosurf_')]
    need(len(gb10_agreed) == 33 and len(gb10_flagless) == 8, 'unexpected job 534 row partition')

    launcher_args = []
    if os.environ.get('SCCACHE'):
        launcher_args = [
            f'-DCMAKE_C_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
            f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}',
        ]

    with tempfile.TemporaryDirectory(prefix='surface-array-flags-') as tmp:
        work = Path(tmp)
        if args.prefix:
            prefix = args.prefix.resolve()
        else:
            orig_prefix = work / 'install-orig'
            prefix = work / 'install-relocated'
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--prefix', str(orig_prefix)],
                   check=True, stdout=sp.DEVNULL)
            shutil.move(str(orig_prefix), str(prefix))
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

        # 1. Clean consumer replay against retained GB10 job 534.
        ag_p, fl_p = work / 'agreed.txt', work / 'flagless.txt'
        sp.run([str(cbld / 'flags_consumer'), str(ag_p), str(fl_p)], check=True, timeout=60)
        got_agreed = ag_p.read_text().strip().splitlines()
        got_flagless = fl_p.read_text().strip().splitlines()

        agreed_diffs = [(g, c) for g, c in zip(gb10_agreed, got_agreed) if g != c]
        need(not agreed_diffs, f'agreed row mismatches vs GB10 job 534: {agreed_diffs[:3]}')

        # 2. Separate flagless (create/query/destroy only) observations vs documented contract.
        flagless_obs_ok = 0
        flagless_doc_ok = 0
        for g, row in zip(gb10_flagless, got_flagless):
            obs_part, doc_part = [s.strip() for s in row.split('|')]
            if obs_part == g:
                flagless_obs_ok += 1
            if doc_part == 'doc_create=1':
                flagless_doc_ok += 1
        need(flagless_obs_ok == 8 and flagless_doc_ok == 8,
             f'flagless mismatch: obs={flagless_obs_ok}/8 doc={flagless_doc_ok}/8')

        # 3. Three fault controls must all be detected.
        def run_fault(exe):
            fa, ff = work / f'{exe}_ag.txt', work / f'{exe}_fl.txt'
            sp.run([str(cbld / exe), str(fa), str(ff)], check=True, timeout=60)
            return sum(1 for a, b in zip(got_agreed, fa.read_text().strip().splitlines()) if a != b)

        d_ch = run_fault('flags_bad_channel')
        d_st = run_fault('flags_bad_status')
        d_ds = run_fault('flags_bad_desc')
        need(d_ch == 1 and d_st == 4 and d_ds == 29,
             f'fault controls failed: ch={d_ch}, status={d_st}, desc={d_ds}')

        print(f'PASS ({cfg}, relocated): 33/33 agreed GB10 job 534 rows exact; '
              f'8/8 flagless create/query/destroy observations separated from documented contract; '
              f'3/3 controls caught (channel={d_ch}/1, status={d_st}/4, desc={d_ds}/29)')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""cudaArrayGetPlane against GB10 gate job 2770 (gb10.txt): probe.cpp's output, line for line.

check.py --exe PROBE          the probe built in the build tree
check.py BUILD-DIR [CONFIG]   the probe built against a relocated installed package

Control: a model that gives a plane for plane 0 of every array, as a planar array would, must not match."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def need(condition, message):
    if not condition:
        sys.exit(message)


def run_cmd(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, text=True, capture_output=True)


def installed(build_dir, config, work):
    staged, prefix = work / 'staged', work / 'relocated'
    cmd = ['cmake', '--install', build_dir, '--prefix', staged] + (['--config', config] if config else [])
    run_cmd(cmd)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    out = work / 'consumer-build'
    run_cmd(['cmake', '-S', HERE / 'consumer', '-B', out, f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'])
    run_cmd(['cmake', '--build', out])
    return out / 'array_get_plane_probe'


def main():
    gb10 = [l for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#')]
    need(len(gb10) == 22 and gb10[-1] == 'done', f'expected 22 GB10 lines, got {len(gb10)}')
    # What the GB10 said, stated: no array has a plane; a NULL array is 400 before anything else.
    for line in gb10[:15]:
        need(line.count('=1/1/unchanged') == 5 and ' malloc=0 ' in line, f'GB10: {line}')
    need(gb10[15:21] == ['null_out rc=1 last=1', 'null_out_plane7 rc=1 last=1', 'null_array rc=400 last=400 out=unchanged',
                         'null_both rc=400 last=400', 'mip_level rc=1 last=1 out=unchanged', 'layered rc=1 last=1 out=unchanged'],
         'GB10 error lines')
    args = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix='array_get_plane_') as tmp:
        if args[:1] == ['--exe']:
            exe, how = Path(args[1]), 'build tree'
        else:
            exe, how = installed(Path(args[0]).resolve(), args[1] if len(args) > 1 else '', Path(tmp)), 'relocated installed package'
        got = run_cmd([exe]).stdout.splitlines()
    need(got == gb10, 'emulator differs from the GB10:\n' + '\n'.join(f'  {a!r} != {b!r}' for a, b in zip(got, gb10) if a != b))
    wrong = [re.sub(r'plane0=1/1/unchanged', 'plane0=0/0/set', l) for l in gb10]
    need(wrong != gb10 and got != wrong, 'the planar control was not told apart')
    print(f'PASS: cudaArrayGetPlane from the {how}: {len(got)} lines equal to GB10 gate job 2770 (15 layouts x 5 planes, '
          f'NULL output, NULL array, both, mipmap level, layered); a model with plane 0 on every array is rejected')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

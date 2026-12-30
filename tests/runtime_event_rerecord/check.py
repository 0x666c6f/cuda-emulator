"""Replay frozen GB10 event traces from a relocated CPU package."""

import difflib
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(build, config, compiler):
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        staged, package = work / 'staged', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', staged],
                       check=True, stdout=subprocess.DEVNULL)
        staged.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        for mode in ('legacy', 'per-thread'):
            options = ['-DCUDA_API_PER_THREAD_DEFAULT_STREAM'] if mode == 'per-thread' else []
            for name in ('rerecord', 'first_record', 'supersede'):
                source = HERE / f'{name}.cpp'
                exe = work / f'{name}-{mode}'
                subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', *options,
                                '-I', package / 'include/cuda-emulator/include', source,
                                archives[0], '-pthread', '-o', exe], check=True)
                output = subprocess.check_output([exe], timeout=25)
                if name == 'supersede':
                    assert not output
                    print(f'{config} {mode}: supersession and invalid-record controls passed')
                    continue
                golden = (HERE / f'{name}-{mode}.txt').read_bytes()
                if output != golden:
                    raise AssertionError(''.join(difflib.unified_diff(
                        golden.decode().splitlines(True), output.decode().splitlines(True),
                        fromfile='GB10', tofile=f'{config} {mode}')))
                print(f'{config} {mode}: {name} matched {len(golden)} GB10 bytes, '
                      f'sha256={hashlib.sha256(golden).hexdigest()}')


if __name__ == '__main__':
    run(*sys.argv[1:])

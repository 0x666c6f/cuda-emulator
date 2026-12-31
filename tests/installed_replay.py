# SPDX-License-Identifier: Apache-2.0
"""Install the package of a build, move it, build a fixture against it alone, and run the CTest of the fixture.

    python3 -IB tests/installed_replay.py CMAKE CTEST CXX BUILD CONFIG FIXTURE [-DNAME=VALUE...] [--only=TEST]

FIXTURE is a folder with a CMake project that has find_package(cuda_emulator) and at least one test. The library is not built again: the
package is the one of BUILD. By the records of the compiler and the linker, every header of the emulator and its library come from the
moved package. A fixture that fails, has no test, or reads the source tree fails here. With --only=TEST, CTest of the fixture runs that
one test alone, and it must be the only one that ran and it must pass: the top level registers each test of a fixture under its own name."""
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
OPTIONS = re.compile(r'-(g|O\w*|DNDEBUG|U_FORTIFY_SOURCE|std=[\w+]+|pthread|rdynamic|f(?!use-ld)[\w=-]+)')  # none of them names a file


def run(*command, **more):
    r = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **more)
    if r.returncode:
        sys.exit(f'{shlex.join(map(str, command))} returned {r.returncode}\n{r.stdout}')
    return r.stdout


def package(cmake, build, config, work, env):
    """The package of the build, moved away from the prefix that it was installed to."""
    run(cmake, '--install', build, '--prefix', work / 'first', *(['--config', config] if config else []), env=env)
    moved = work / 'moved package'
    shutil.move(work / 'first', moved)
    run(sys.executable, '-IB', ROOT / 'tools/check_core.py', '--package', moved, env=env)
    return moved


def ran_in(record):
    """The folder that the compiler or the linker ran in, which its relative names start from: the one with CMakeFiles/."""
    return next((p.parent for p in record.parents if p.name == 'CMakeFiles'), record.parent)


def record_of(link):
    """The option by which CMake 3.31 and later have the linker write down what it read, beside link.txt. It names an output. Only this one name is
    taken, and none with a comma: behind that the linker would find a further option or an input."""
    name = (link.parent / 'link.d').relative_to(ran_in(link)).as_posix()
    return None if ',' in name else f'-Wl,--dependency-file={name}'


def linked(link, moved):
    """Nothing but options of the compiler, objects of the fixture and archives of the package. What is not known here is refused."""
    base, words, archives = ran_in(link), shlex.split(link.read_text())[1:], 0
    while words:
        word = words.pop(0)
        if word == '-o':
            words.pop(0)
        elif word.endswith('.a') and moved in (base / word).resolve().parents:
            archives += 1
        elif not (word.endswith('.o') and base in (base / word).resolve().parents or OPTIONS.fullmatch(word) or word == record_of(link)):
            sys.exit(f'{link.parent.name} is linked with {word}, which is not of the package')
    if not archives:
        sys.exit(f'{link.parent.name} is linked without the package')


def origins(consumer, moved, build):
    """What was read and linked, by the dependency files and the link lines."""
    include, seen = moved / 'include/cuda-emulator', 0
    rules = list(consumer.rglob('*.o.d'))
    for rule in rules:
        for name in shlex.split(rule.read_text().replace('\\\n', ' ').split(':', 1)[1]):
            path = (ran_in(rule) / name).resolve()
            seen += include in path.parents
            if not path.is_file():
                sys.exit(f'{rule.name} has {name}, which is not there')
            if ROOT / 'emu' in path.parents or build in path.parents:
                sys.exit(f'{rule.name} has read {path}, which is not of the package')
    links = list(consumer.rglob('link.txt'))
    for link in links:
        linked(link, moved)
    if not rules or not links or not seen:
        sys.exit(f'{len(rules)} dependency files, {len(links)} link lines and {seen} headers of the package: nothing to check')
    return f'{len(links)} programs of the moved package, {seen} headers read'


def main(cmake, ctest, cxx, build, config, fixture, *defines):
    only = [d[len('--only='):] for d in defines if d.startswith('--only=')]
    defines = [d for d in defines if not d.startswith('--only=')]
    if len(only) > 1 or (only and not re.fullmatch(r'[A-Za-z0-9_.+-]+', only[0])):
        sys.exit('--only takes one test name')
    env = {k: v for k, v in os.environ.items() if k not in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'CMAKE_PREFIX_PATH', 'cuda_emulator_DIR')}
    env['LC_ALL'] = 'C'
    with tempfile.TemporaryDirectory(prefix='installed-replay-') as folder:
        work = Path(folder).resolve()
        moved, consumer = package(cmake, build, config, work, env), work / 'consumer'
        run(cmake, '-G', 'Unix Makefiles', '-S', fixture, '-B', consumer, f'-DCMAKE_CXX_COMPILER={cxx}', f'-DCMAKE_BUILD_TYPE={config or "Release"}',
            f'-DCMAKE_PREFIX_PATH={moved}', '-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF', '-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF', *defines, env=env)
        run(cmake, '--build', consumer, env=env)
        print(origins(consumer, moved, Path(build).resolve()))
        said = run(ctest, '--output-on-failure', '--no-tests=error', '-V', *(['-R', f'^{re.escape(only[0])}$'] if only else []), cwd=consumer, env=env)
        print(said)
        # A skipped or disabled test counts as passed, and an older CTest does not know --no-tests.
        if '100% tests passed' not in said or any(s in said for s in ('***Skipped', '***Not Run', 'The following tests did not run:')):
            sys.exit('not every test of the fixture ran')
        if only:
            rows = re.findall(r'^\s*\d+/(\d+) Test\s+#\d+: (\S+) \.+\s+(\S+)', said, re.M)
            if rows != [('1', only[0], 'Passed')] or '100% tests passed, 0 tests failed out of 1' not in said:
                sys.exit(f'{only[0]} is not the one test that ran and passed: {rows}')


if __name__ == '__main__':
    if len(sys.argv) < 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])

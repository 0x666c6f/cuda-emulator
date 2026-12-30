# SPDX-License-Identifier: Apache-2.0
"""installed_replay.py has to accept a right fixture, and to refuse each of these for its own reason.

    python3 -IB tests/installed_replay_controls/check.py CMAKE CTEST CXX BUILD CONFIG"""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROJECT = """cmake_minimum_required(VERSION 3.16)
project(control LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
enable_testing()
add_executable(app main.cpp)
target_link_libraries(app PRIVATE cuda_emulator::cuda_emulator)
"""
TEST = 'add_test(NAME app COMMAND app)\n'
RELATIVE = 'file(RELATIVE_PATH emu "${CMAKE_BINARY_DIR}" "%s/emu")\ntarget_compile_options(app PRIVATE "-I${emu}")\n' % ROOT
RECORD = 'target_link_options(app PRIVATE "-Wl,--dependency-file=%s")\n'
# {name: (the rest of CMakeLists.txt, what is said, or None when it is right)}
CASES = {
    'right': (TEST, None),
    'source tree': (TEST + f'target_include_directories(app BEFORE PRIVATE "{ROOT}/emu")\n', 'emu/api.h, which is not of the package'),
    'source tree, relative': (TEST + RELATIVE, 'emu/api.h, which is not of the package'),
    'shared library': (TEST + 'target_link_libraries(app PRIVATE "@/libextra.so")\n', 'which is not of the package'),  # its folder for the loader is refused first
    'library by name': (TEST + 'target_link_libraries(app PRIVATE "-L@" -lextra)\n', 'which is not of the package'),
    'library for the linker': (TEST + 'target_link_libraries(app PRIVATE "-Wl,@/libextra.so")\n', 'libextra.so, which is not of the package'),
    # CMake 3.31 writes this option by itself: an output, but only with this one name
    'record of the linker': (TEST + RECORD % 'CMakeFiles/app.dir/link.d', None),
    'record of the linker, then a library': (TEST + RECORD % 'CMakeFiles/app.dir/link.d,@/libextra.so', 'libextra.so, which is not of the package'),
    'record of the linker, elsewhere': (TEST + RECORD % '@/link.d', 'link.d, which is not of the package'),
    'record of the linker, another name': (TEST + RECORD % 'CMakeFiles/app.dir/main.d', 'main.d, which is not of the package'),
    'skipped': (TEST + 'set_tests_properties(app PROPERTIES SKIP_RETURN_CODE 0)\n', 'not every test of the fixture ran'),
    'disabled': (TEST + 'add_test(NAME off COMMAND app)\nset_tests_properties(off PROPERTIES DISABLED TRUE)\n', 'not every test of the fixture ran'),
    'no test': ('', 'No tests were found'),
    'wrong': ('add_test(NAME app COMMAND app wrong)\n', 'tests failed'),
}


def main(cmake, ctest, cxx, build, config):
    with tempfile.TemporaryDirectory(prefix='replay-controls-') as folder:
        work = Path(folder).resolve()
        (work / 'extra.cpp').write_text('int extra() { return 0; }\n')
        subprocess.run([cxx, '-shared', '-fPIC', '-Wl,-soname,libextra.so', work / 'extra.cpp', '-o', work / 'libextra.so'], check=True)
        bad = 0
        for i, (name, (rest, reason)) in enumerate(CASES.items()):
            fixture = work / str(i)
            fixture.mkdir()
            (fixture / 'main.cpp').write_text('#include "api.h"\nint main(int n, char**) { emu::require_build(); return n > 1; }\n')
            (fixture / 'CMakeLists.txt').write_text(PROJECT + rest.replace('@', str(work)))
            r = subprocess.run([sys.executable, '-IB', ROOT / 'tests/installed_replay.py', cmake, ctest, cxx, build, config, fixture],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            right = r.returncode == 0 if reason is None else r.returncode == 1 and reason in r.stdout
            bad += not right
            print(f"{'as expected' if right else 'WRONG'}: {name}, exit {r.returncode}" + ('' if right else f'\n{r.stdout}'))
        return bool(bad)


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))

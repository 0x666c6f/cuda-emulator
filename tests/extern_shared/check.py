# SPDX-License-Identifier: Apache-2.0
"""Kernels that name the shared memory of their launch as `extern __shared__ T s[];`, unchanged, against the words of a GB10.

    python3 -IB tests/extern_shared/check.py CXX LIBRARY RACES_LIBRARY"""
import concurrent.futures
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", "-I", ROOT / "emu", "-I", ROOT / "emu/include"]
RACES = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
NAMES = {"_ZN12_GLOBAL__N_110of_no_nameE", "_ZN5inner14of_a_namespaceE", "of_16_bits", "of_a_kernel", "of_a_template", "of_the_file", "pairs"}


def need(value, *message):
    if not value:
        sys.exit(" ".join(map(str, message)))


def run(*cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=120)


def tool(*files):
    return run(sys.executable, "-IB", ROOT / "tools/shared_memory.py", *files)


def main():
    cxx, library, races = sys.argv[1:]
    # One byte and not 0: with 0 the kernel still starts the crash reporter at each expected abort
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    golden = (HERE / "golden.txt").read_text()
    with tempfile.TemporaryDirectory(prefix="extern-shared-") as tmp:
        tmp = Path(tmp)

        def compiled(name, source, *more):
            p = run(cxx, *FLAGS, *more, "-include", "nvcc.h", "-c", HERE / source, "-o", tmp / f"{name}.o")
            need(p.returncode == 0, name, p.stderr)
            return tmp / f"{name}.o"

        def program(name, source, *more):
            file = compiled(name, source, *more)
            flags = tool(file)
            need(flags.returncode == 0, name, flags.stderr)
            checked = [races] if "-DCUDA_EMU_SHARED_RACES" in more else []
            p = run(cxx, file, *checked, *flags.stdout.split(), library, "-pthread", "-o", tmp / name)
            need(p.returncode == 0, name, p.stderr)
            return tmp / name, {f.split("=")[1] for f in flags.stdout.split()} - {"cuda_emu_names_launch_memory"}

        def words(name, *more):
            exe, names = program(name, "main.cpp", *more)
            need(names == NAMES, name, "other names:", names)
            for blocks in ([], ["3"], ["7"]):
                p = run(exe, *blocks)
                need(p.returncode == 0 and p.stdout == golden, name, blocks, "not the words of a GB10:", p.stdout, p.stderr)
            p = run(exe, "own")
            need(p.returncode == -signal.SIGABRT and "emu::shared_region() in a program" in p.stderr, name, "two shared memories do not stop:", p.stderr)
            return f"{name}: 9 launches with the words of a GB10, with 1, 3 and 7 blocks at once"

        def stops(name, *more):
            exe, _ = program(name, "controls.cpp", *more)
            wrong = {"past": "a write past the block's shared memory", "race": "a data race in shared memory"} if more[1:] else {}
            for kind, message in {"synchronized": "", **wrong}.items():
                p = run(exe, kind)
                need((p.returncode == -signal.SIGABRT and message in p.stderr) if message else p.returncode == 0, name, kind, p.returncode, p.stderr)
            return f"{name}: {len(wrong)} wrong uses stop"

        def refused(_):
            file = compiled("bare", "main.cpp", "-O2")
            p = run(cxx, file, library, "-pthread", "-o", tmp / "bare")
            need(p.returncode and "of_the_file" in p.stderr, "it links without the flags")
            need(b"cuda_emu_launch_memory" not in run_bytes("nm", program_without(file)), "a program without the flags has the memory")
            twice = compiled("twice", "controls.cpp", "-O2", "-DTWICE")
            for bad, message in ((twice, "They are one memory"), (HERE / "check.py", "is no object file"), (Path("/bin/true"), "is no object file")):
                p = tool(bad)
                need(p.returncode and not p.stdout and message in p.stderr, bad, "is not refused:", p.stdout, p.stderr)
            return "one function with two names, a text and a program are refused"

        def run_bytes(*cmd):
            return subprocess.run([str(c) for c in cmd], capture_output=True, check=True).stdout

        def program_without(_):
            (tmp / "none.cpp").write_text('#include "cuda_builtins.h"\nalignas(128) static thread_local char s[8192];\nint main() { emu::shared_region(s, 8192); emu::run_grid(1, 32, 64, [] {}); }\n')
            p = run(cxx, *FLAGS, tmp / "none.cpp", library, "-o", tmp / "none")
            need(p.returncode == 0 and run(tmp / "none").returncode == 0, "a program without such a name", p.stderr)
            p = run(cxx, *FLAGS, tmp / "none.cpp", "-Wl,--whole-archive", library, "-Wl,--no-whole-archive", "-o", tmp / "whole")
            need(p.returncode == 0 and run(tmp / "whole").returncode == 0, "the same with all of the library", p.stderr)
            return tmp / "none"

        jobs = [(words, "O0", "-O0"), (words, "O2", "-O2"), (words, "races", "-O2", *RACES), (stops, "controls", "-O2"), (stops, "controls_races", "-O2", *RACES), (refused, None)]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for line in pool.map(lambda job: job[0](*job[1:]), jobs):
                print(line)


if __name__ == "__main__":
    main()

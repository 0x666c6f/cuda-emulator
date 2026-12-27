#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The generator's first state in builds with and without -fno-extern-tls-init, at five optimisation levels.

  check.py

check.cpp has to pass in every build. It has to fail with the flag, at every level, on a copy of the core in which
emu::Block has a member that needs an initializer to run, as it had before. At -O0 the copy crashes: there the
initializer runs late, with those of the scheduler's own variables, and clears what shared_region() has set.
Exit status: 0 right, 1 wrong.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -Wall -Wextra -Werror -fno-strict-aliasing -U_FORTIFY_SOURCE -ffp-contract=off -pthread -DGENERATOR_THREADS".split()
LEVELS, FLAG = ("-O0", "-Og", "-O1", "-O2", "-O3"), "-fno-extern-tls-init"
MODES = ("default", "seed", "thread")
MEMBER = "  void* unused_fibers[sizeof(std::vector<std::unique_ptr<Fiber>>) / sizeof(void*)] = {};"
GUARD = "static_assert((Block(), true) && std::is_trivially_destructible<Block>::value,"


def build(folder, core, *options):
    out = Path(tempfile.mkdtemp(dir=folder)) / "check"
    done = subprocess.run(["g++", *FLAGS, *options, f"-I{core}", f"-I{core / 'include'}", HERE / "check.cpp", core / "cuda_emu.cpp", "-o", out],
                          capture_output=True, text=True, timeout=120)
    return out, done


def failures(folder, core, *options):
    """The modes that fail, and the lines that say so."""
    out, done = build(folder, core, *options)
    if done.returncode:
        raise RuntimeError(done.stderr)
    runs = {mode: subprocess.run([out, mode], capture_output=True, text=True, timeout=60) for mode in MODES}
    return {mode: [line for line in run.stdout.splitlines() if line.startswith("WRONG")] or [f"exit {run.returncode}"] for mode, run in runs.items() if run.returncode}


def main():
    wrong = 0
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(8) as pool:
        before = Path(directory) / "before"
        shutil.copytree(CORE, before)
        text = (before / "cuda_emu.h").read_text()
        if text.count(MEMBER) != 1 or text.count(GUARD) != 1:
            sys.exit("the core has no such member or guard")
        member = text.replace(MEMBER, "  std::vector<std::unique_ptr<Fiber>> unused_fibers;")
        (before / "cuda_emu.h").write_text(member)
        guarded = build(directory, before, "-O0")[1]
        right = guarded.returncode and "B must need no code" in guarded.stderr
        wrong += not right
        print("ok" if right else "WRONG", "the core does not compile with such a member")
        (before / "cuda_emu.h").write_text(member.replace(GUARD, "static_assert(true,"))
        jobs = [(core, level, flags, pool.submit(failures, directory, core, level, *flags)) for core in (CORE, before) for flags in ((FLAG,), ()) for level in LEVELS]
        for core, level, flags, job in jobs:
            failed = job.result()
            right = bool(failed) == (core is before and bool(flags))
            wrong += not right
            print("ok" if right else "WRONG", "the core" if core is CORE else "copy with the member and no guard", level, *flags, "fails:" if failed else "passes",
                  "; ".join(f"{mode}: {lines[0].removeprefix('WRONG ')}" for mode, lines in failed.items()))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

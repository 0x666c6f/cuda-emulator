# SPDX-License-Identifier: Apache-2.0
"""Replay a GB10's classes, signs and comparisons of a float by cuda::std on the CPU.

    python3 -IB tests/libcudacxx_fpclass/check.py LIBCUDACXX [BUILD CONFIG]

LIBCUDACXX is a toolkit's include/cccl. With BUILD and CONFIG it installs the package of that build, moves it, and takes the headers from there, else from this tree.
It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true, and also with controls that have to be refused, three of them for exactly the
answers that they change by the definition."""
import os, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CLASS, TRAITS = "fpclassify.h", "traits.h"
PLAIN, SIGN = "the compiler's builtins, which keep subnormal numbers", "x < 0 for signbit"
# Changes to the two headers in front of libcu++, all with -ftz=true: file, old, new
FAULTS = {PLAIN: [(CLASS, "#ifdef CUDA_EMU_FTZ", "#if 0"), (TRAITS, "#ifdef CUDA_EMU_FTZ", "#if 0"),
                  (TRAITS, "#if defined(CUDA_EMU_FTZ) && ", "#if 0 && ")],
          "a subnormal number as a normal one": [(CLASS, "? subnormal : zero;", "? subnormal : k == 3 ? normal : zero;")],
          "2^-126 as a subnormal number": [(TRAITS, "x < 0x1p-126f", "x <= 0x1p-126f")],
          "positive subnormal numbers alone": [(TRAITS, "x > -0x1p-126f", "x >= 0.0f")]}
OTHERS = 0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x7FC00000
M, INF, LEAST = 0x7FFFFFFF, 0x7F800000, 0x00800000


def rule(w, ftz):
    """The 48 answers by the bits: FP_NAN 0, FP_INFINITE 1, FP_ZERO 2, FP_SUBNORMAL 3, FP_NORMAL 4. The sign is that of the word in both modes."""
    a = w & M
    order = lambda v: 0 if ftz and v & M < LEAST else -(v & M) if v > M else v
    kind = 0 if a > INF else 1 if a == INF else 4 if a >= LEAST else 2 if a == 0 or ftz else 3
    out = [kind, kind == 4, kind == 0, kind == 1, kind > 1, w > M]
    for y in OTHERS:
        p, q = order(w), order(y)
        out += [False] * 5 + [True] if a > INF or y & M > INF else [p > q, p >= q, p < q, p <= q, p != q, False]
    return "".join(str(int(v)) for v in out)


def table(): return [(int(w, 16), {"keep": keep, "ftz": ftz}) for w, keep, ftz in map(str.split, (HERE / "words.txt").read_text().splitlines())]


def replay(job):
    build, mode, fault, emu, lib, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{(PLAIN, SIGN, *FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault in FAULTS:
        shutil.copytree(emu, out / "emu")
        emu = out / "emu"
        for name, old, new in FAULTS[fault]:
            file = emu / "include/cuda/std/__cmath" / name
            text = file.read_text()
            if text.count(old) != 1: return [f"{fault}: its place is not once in {name}, so the control has to be written anew"], 1
            file.write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", *BUILDS[build], *MODES[mode], "-DCCCL_DISABLE_FP16_SUPPORT", *(["-DSIGN_BY_COMPARISON"] if fault == SIGN else []),
                    f"-I{emu}", f"-I{emu / 'include'}", "-isystem", lib, HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "words.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == asked if wrong else refused == due[fault] > 0 if fault in due else 0 < refused < asked if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('answers made wrong' if wrong else 'the headers')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    lib, rows = pathlib.Path(sys.argv[1]).resolve(), table()
    off = sum(rule(w, m == "ftz") != want[m] for w, want in rows for m in MODES)
    print(f"{off} of {2 * len(rows)} lines of answers are not as the bits have it")
    differ = lambda a, b: sum(x != y for x, y in zip(a, b))
    due = {PLAIN: sum(differ(want["keep"], want["ftz"]) for _, want in rows), SIGN: sum(w > M and (w & M == 0 or w & M > INF) for w, _ in rows),
           "a subnormal number as a normal one": sum(0 < w & M < LEAST for w, _ in rows)}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) > 2:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[2], "--config", sys.argv[3], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = moved.rglob("device_math.h")
            emu = header.parent
        jobs = [(b, m, fault, emu, lib, work, due, 48 * len(rows)) for b in BUILDS for m in MODES for fault in (None, SIGN, *(FAULTS if m == "ftz" else ()))]
        done = list(pool.map(replay, jobs))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())

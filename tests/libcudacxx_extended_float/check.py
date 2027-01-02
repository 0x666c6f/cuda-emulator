# SPDX-License-Identifier: Apache-2.0
"""libcu++ of CCCL 3.5 with FP16 and BF16 support on, behind nvcc.h, for __half and __nv_bfloat16 of the emulator.

    python3 -IB tests/libcudacxx_extended_float/check.py CXX LIBRARY LIBCUDACXX

LIBRARY is libcuda_emulator_sim.a of the build; LIBCUDACXX is a toolkit's include/cccl. check.cpp is built with the half classes and without them, as Debug (-O0) and Release (-O3), with
nothing that turns CCCL's FP16 or BF16 support off. Each build must give cuda::std::numeric_limits as IEEE's definitions have them, the class,
isnan, isinf, isfinite, isnormal and signbit of all 65,536 words of each type, and the word back through cuda::std::bit_cast.
Controls that have to be refused: the build with CCCL_DISABLE_FP16_SUPPORT and CCCL_DISABLE_BF16_SUPPORT, and one answer changed."""
import math, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
CLASSES = {"classes": ["-DCUDA_EMU_ENABLE_HALF_CLASSES"], "plain": []}
OFF = ["-DCCCL_DISABLE_FP16_SUPPORT", "-DCCCL_DISABLE_BF16_SUPPORT"]
TYPES = {"half": (5, 10), "bf16": (8, 7)}  # exponent bits, fraction bits


def expected():
    out = []
    for name, (e, m) in TYPES.items():
        bias, digits = (1 << (e - 1)) - 1, m + 1
        top = ((1 << e) - 2) << m | ((1 << m) - 1)
        largest = (2 - 2.0 ** -m) * 2.0 ** bias
        out.append(f"{name} specialized 1")
        out.append(f"{name} fields {digits} {math.floor((digits - 1) * math.log10(2))} {math.ceil(digits * math.log10(2) + 1)} 2 {2 - bias} "
                   f"{math.ceil(math.log10(2.0 ** (1 - bias)))} {bias + 1} {math.floor(math.log10(largest))} 1 1 1 1")
        out.append(f"{name} words {1 << m:04x} {top:04x} {top | 1 << (e + m):04x} {(bias - m) << m:04x} {((1 << e) - 1) << m:04x} 0001 1")
        total = 0
        for w in range(0x10000):
            a, f = w & 0x7FFF, w & ((1 << m) - 1)
            x = a >> m
            k = (0 if f else 1) if x == (1 << e) - 1 else 4 if x else 3 if f else 2
            out.append(f"{name} {w:04x} {k}{int(k == 0)}{int(k == 1)}{int(k > 1)}{int(k == 4)}{w >> 15}1")
            total += k
        out.append(f"{name} done {total}")
    return out


def build(cxx, library, lib, flags, exe):
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", *flags, "-include", ROOT / "emu/nvcc.h", f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}",
                        "-isystem", lib, HERE / "check.cpp", library, "-ldl", "-pthread", "-o", exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    return r.returncode, r.stdout


def run(exe):
    return subprocess.run([exe], stdout=subprocess.PIPE, text=True, check=True, timeout=120).stdout.splitlines()


def differences(got, want):
    if len(got) != len(want):
        return [f"{len(got)} lines, not {len(want)}"]
    return [f"{g!r}, not {w!r}" for g, w in zip(got, want) if g != w][:5]


def main(cxx, library, lib):
    want = expected()
    with tempfile.TemporaryDirectory(prefix="extended-float-") as work:
        work = pathlib.Path(work)
        jobs = [(c, b) for c in CLASSES for b in BUILDS]
        def one(job):
            c, b = job
            exe = work / f"{c}-{b}"
            code, text = build(cxx, library, lib, [*BUILDS[b], *CLASSES[c]], exe)
            if code:
                return f"{c} {b}: does not build\n{text[-3000:]}"
            bad = differences(run(exe), want)
            return f"{c} {b}: " + "; ".join(bad) if bad else None
        with ThreadPoolExecutor(4) as pool:
            failures = [f for f in pool.map(one, jobs) if f]
        if failures:
            sys.exit("\n".join(failures))
        print(f"{len(jobs)} builds: numeric_limits and {2 * 65536} words of __half and __nv_bfloat16 as IEEE defines them")
        # Controls.
        exe = work / "support-off"
        code, text = build(cxx, library, lib, [*BUILDS["Release"], *CLASSES["classes"], *OFF], exe)
        if code:
            sys.exit(f"the control with CCCL's FP16 and BF16 support off does not build\n{text[-2000:]}")
        if run(exe)[:1] != ["half specialized 0"] or "bf16 specialized 0" not in run(exe):
            sys.exit("with CCCL's FP16 and BF16 support off libcu++ still answers for the types: the check does not see that support")
        changed = list(want)
        changed[100] = changed[100][:-3] + ("0" if changed[100][-3] == "1" else "1") + changed[100][-2:]
        if not differences(run(work / "classes-Release"), changed) or differences(run(work / "classes-Release"), want):
            sys.exit("one changed answer is not seen")
        print("controls refused: support off, one changed answer")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tell a fused `sq += acc * acc` from an unfused one in the slot reduction of Sparkplug's unchanged k06_experts.cu.

  check.py SPARKPLUG_ROOT

See README.md. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "k06_reduce"))
import check as reduction  # tests/k06_reduce/check.py: its launcher, comparison, pins and flags
import oracle

SEED = 86
WAYS = ("once", "twice", "fp64")  # one rounding; two; the sum rounded to FP64 and then to FP32
# The two values of one thread, and the FP32 sum of their squares in each of the ways, worked out by hand in README.md
SUMS = {
    "pair": ((1.0, 4097.0), (16785410, 16785408, 16785410)),
    "sticky": ((2.0 ** -15, 4097.0), (16785410, 16785408, 16785408)),
    "swapped": ((4097.0, 1.0), (16785408, 16785408, 16785408)),
}
# The columns of out in which one rounding, and FP64, give another word than two roundings do
SHOWN = {"pair": ([256], [256]), "sticky": ([256], []), "swapped": ([], []), "width": ([80, 293, 399, 682], [80, 293, 399, 682])}
LINE = "    sq += acc * acc;\n"
# What takes the place of the line, and the way of rounding that the build must then have in every case
BUILDS = {
    "unchanged": (LINE, "twice"),
    "fused": ("    sq = fmaf(acc, acc, sq);\n", "once"),
    "summed in FP64": ("    sq = (float)((double)acc * acc + sq);\n", "fp64"),
    "only a thread's first square fused": ("    sq = j < 256u ? fmaf(acc, acc, sq) : sq + acc * acc;\n", "twice"),
}


def outputs(case):
    """The case's out in each of the ways of rounding."""
    total, scale = oracle.array("f", case.y.tobytes()), oracle.bf16_values(case.weight)

    def out(once):
        return [oracle.bf16(v) for v in oracle.scaled(total, oracle.factor(total, case.eps, once), scale)]

    with mock.patch.object(oracle, "fused", lambda a, b, c: oracle.f32([a * b + c])[0]):  # Python's own FP64
        fp64 = out(True)
    return {"once": out(True), "twice": out(False), "fp64": fp64}


def two(first, second):
    """Zeros but for columns 0 and 256, which are one thread's. 289 is 17 * 17, and 1.1875 a weight for which 17 times it is a tie."""
    values = [0.0] * 289
    values[0], values[256] = first, second
    return reduction.Case(1, 1, 289, 0.0, 0, oracle.words(values), [0x3F98] * 289)


def width():
    """The model's width and eps, and no zeros. The seed was searched for; the weights bring the results next to a tie."""
    rng, k, choice = random.Random(SEED), 768, range(0x3F00, 0x3F80)
    total = oracle.f32([rng.randrange(-2 ** 23, 2 ** 23) / 2 ** 21 for _ in range(k)])
    r, scale = oracle.factor(total, oracle.f32([1e-5])[0], False), oracle.bf16_values(choice)
    weight = [min((abs(word % 65536 - 32768), w) for word, w in zip(oracle.words(oracle.scaled([v] * len(choice), r, scale)), choice))[1] for v in total]
    return reduction.Case(1, 1, k, 1e-5, 0, oracle.words(total), weight)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.byteorder != "little" or not sys.platform.startswith("linux"):
        reduction.invalid("needs little-endian Linux")
    for tool in ("g++", "sha256sum"):
        if not shutil.which(tool):
            reduction.invalid(f"{tool} is missing")
    sparkplug = Path(sys.argv[1]).resolve()
    for path, digest in reduction.PINNED.items():
        if not (sparkplug / path).is_file() or hashlib.sha256((sparkplug / path).read_bytes()).hexdigest() != digest:
            reduction.invalid(f"{path} is not the pinned one")
    if subprocess.run(["sha256sum", "--strict", "--quiet", "-c", reduction.ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug).returncode:
        reduction.invalid("a header is not the pinned one")
    text, failed = (sparkplug / reduction.KERNEL).read_text(), []
    if text.count(LINE) != 1:
        reduction.invalid("the line is not there once")

    def expect(name, got, want):
        print(f"{name}: {got}" + ("" if got == want else f", NOT {want}"), flush=True)
        failed.extend([name] if got != want else [])

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
        folder = Path(directory)
        subprocess.run(["g++", *reduction.FLAGS, HERE / "scalar.cpp", "-o", folder / "scalar"], check=True, timeout=60)
        for name, ((a, b), sums) in SUMS.items():
            want = " ".join(f"{w:08x}" for w in oracle.words(sums))
            expect(f"scalar {name}", reduction.execute(folder / "scalar", *(f"{w:08x}" for w in oracle.words([a, b]))).stdout.strip(), want)
            exact = [oracle.fused(b, b, oracle.fused(a, a, 0.0)), oracle.f32([oracle.f32([b * b])[0] + oracle.f32([a * a])[0]])[0]]
            expect(f"oracle {name}", " ".join(f"{w:08x}" for w in oracle.words(exact)), want[:17])
        expect("smallest pair of whole numbers", reduction.execute(folder / "scalar", "sweep").stdout.strip(), "1 4097")

        common = [pool.submit(reduction.compiled, folder / f"{i}.o", sparkplug, reduction.ROOT / source) for i, source in enumerate(("adapters/sparkplug/runtime.cpp", "emu/cuda_emu.cpp"))]
        cases = {name: two(*values) for name, (values, _) in SUMS.items()} | {"width": width()}
        outs = {name: outputs(case) for name, case in cases.items()}
        for name, case in cases.items():
            (folder / f"{name}.in").write_bytes(case.input())
            shown = tuple([i for i, (a, b) in enumerate(zip(outs[name][way], outs[name]["twice"])) if a != b] for way in ("once", "fp64"))
            expect(f"columns {name}", shown, SHOWN[name])
        words = [f"{outs['pair'][way][256]:04x}" for way in WAYS]
        expect("column 256 of pair", " ".join(words), "41a1 41a2 41a1")

        def build(item):
            i, (line, way) = item
            source = sparkplug / reduction.KERNEL
            if line != LINE:
                source = folder / f"build{i}.cu"
                source.write_text(text.replace(LINE, line))
            own = reduction.compiled(folder / f"build{i}.o", sparkplug, HERE.parent / "k06_reduce/launch.cpp", f'-DK06_SOURCE="{source}"', "-w")
            subprocess.run(["g++", own, *(x.result() for x in common), "-o", folder / f"build{i}"], check=True, timeout=60)
            return folder / f"build{i}", way

        for name, (program, way) in zip(BUILDS, pool.map(build, enumerate(BUILDS.values()))):
            for case_name, case in cases.items():
                got = []  # the ways of rounding whose y and out the build has, bit for bit
                for other in WAYS:
                    case.out = outs[case_name][other]
                    if reduction.judge(program, folder, case_name, case)[0] is None:
                        got.append(other)
                expect(f"{name}, {case_name}", got, [other for other in WAYS if outs[case_name][other] == outs[case_name][way]])
    print("FAIL: " + ", ".join(failed) if failed else "PASS: the emulator rounds twice. What a device build does is not tested here")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

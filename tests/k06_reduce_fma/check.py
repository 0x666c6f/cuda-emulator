#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tell a fused `sq += acc * acc` from an unfused one in the slot reduction of Sparkplug's unchanged k06_experts.cu, and
check adapters/sparkplug/k06_fused_square.h, which fuses it.

  check.py SPARKPLUG_ROOT

See README.md. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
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

LAUNCH = HERE.parent / "k06_reduce/launch.cpp"
SEED = 86
WAYS = ("once", "twice", "fp64")  # one rounding; two; the sum rounded to FP64 and then to FP32
# The two values of one thread, and the FP32 sum of their squares in each of the ways, worked out by hand in README.md
SUMS = {
    "pair": ((1.0, 4097.0), (16785410, 16785408, 16785410)),
    "sticky": ((2.0 ** -15, 4097.0), (16785410, 16785408, 16785408)),
    "swapped": ((4097.0, 1.0), (16785408, 16785408, 16785408)),
}
# The columns of out in which one rounding, and FP64, give another word than two roundings do
SHOWN = {"pair": ([256], [256]), "sticky": ([256], []), "swapped": ([], []), "width": ([80, 293, 399, 682], [80, 293, 399, 682]),
         "gb10_ring": ([686], [686]), "gb10_moe": ([309], [309])}
# Rows that a GB10 wrote, by their names in tests/k06_reduce_gb10/rows.txt
GB10 = {"gb10_ring": "w25_prefill_ring_row_109", "gb10_moe": "mxfp4_moe_row_15"}
LINE = "    sq += acc * acc;\n"
# What takes the place of the line, and the way of rounding that the build must then have in every case
BUILDS = {
    "unchanged": (LINE, "twice"),
    "fused": ("    sq = fmaf(acc, acc, sq);\n", "once"),
    "summed in FP64": ("    sq = (float)((double)acc * acc + sq);\n", "fp64"),
    "only a thread's first square fused": ("    sq = j < 256u ? fmaf(acc, acc, sq) : sq + acc * acc;\n", "twice"),
}

SWITCH = reduction.ROOT / "adapters/sparkplug/k06_fused_square.h"
FMA = "emu::fma_rn(p.a, p.b, sum)"
# The same for the switch: what takes the place of its fused multiply-add. The kernel file is the unchanged one
SWITCHES = {
    "switch": (FMA, "once"),
    "switch that rounds twice": ("emu::add_rn(sum, emu::mul_rn(p.a, p.b))", "twice"),
    "switch that sums in FP64": ("(float)((double)p.a * p.b + sum)", "fp64"),
}
# What the preprocessor's output has with the switch in place of the kernel's line, but for the switch's own lines
FUSED_LINE = "    sq += ::k06_fused::factor<1>(acc) * ::k06_fused::factor<2>(acc);"
MOVED = "does not have its sum of squares on the pinned line"
# What takes the place of the line, or stands before the file, and why the switch must not compile then
REFUSED = {
    "a line more before it": (None, MOVED),
    "another value squared": ("    sq += sum_s[j] * sum_s[j];\n", MOVED),
    "two sums on the line": ("    sq += acc * acc; sq += acc * acc;\n", MOVED),
    "no product": ("    sq += acc;\n", "no match for ‘operator+=’"),
    "a difference": ("    sq -= acc * acc;\n", "no match for ‘operator-=’"),
    "three factors": ("    sq += acc * acc * acc;\n", "no match for ‘operator*’"),
    "another term": ("    sq += acc * acc + p.eps;\n", "no match for ‘operator+’"),
    "one factor another value": ("    sq += acc * sum_s[j] * acc;\n", "no match for ‘operator*’"),
    "no sum": ("    sq = acc * acc;\n", "cannot convert"),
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


def gb10():
    """The cases of GB10, and what the device wrote for out. The sums of a row's slots are its one slot here."""
    lines = [line.split() for line in (HERE.parent / "k06_reduce_gb10/rows.txt").read_text().splitlines() if line[0] != "#"]
    rows = {tuple(line[:len(line) - 768]): [int(word, 16) for word in line[-768:]] for line in lines}
    return ({case: reduction.Case(1, 1, 768, 1e-5, 0, rows["sums", name], rows["weight",]) for case, name in GB10.items()},
            {case: rows["out", name] for case, name in GB10.items()})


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
        device_cases, device = gb10()
        cases |= device_cases
        outs = {name: outputs(case) for name, case in cases.items()}
        for name, case in cases.items():
            (folder / f"{name}.in").write_bytes(case.input())
            shown = tuple([i for i, (a, b) in enumerate(zip(outs[name][way], outs[name]["twice"])) if a != b] for way in ("once", "fp64"))
            expect(f"columns {name}", shown, SHOWN[name])
        for name, words in device.items():
            expect(f"out on a GB10 {name}", [way for way in WAYS if list(outs[name][way]) == words][:1], ["once"])
        words = [f"{outs['pair'][way][256]:04x}" for way in WAYS]
        expect("column 256 of pair", " ".join(words), "41a1 41a2 41a1")

        kernel, builds, programs = sparkplug / reduction.KERNEL, BUILDS | SWITCHES, {}

        def build(item):
            i, (line, way) = item
            source = kernel
            if line in (own for own, _ in SWITCHES.values()):
                source = folder / f"build{i}.h"
                source.write_text(SWITCH.read_text().replace(FMA, line))
            elif line != LINE:
                source = folder / f"build{i}.cu"
                source.write_text(text.replace(LINE, line))
            own = reduction.compiled(folder / f"build{i}.o", sparkplug, LAUNCH, f'-DK06_SOURCE="{source}"', "-w")
            subprocess.run(["g++", own, *(x.result() for x in common), "-o", folder / f"build{i}"], check=True, timeout=60)
            return folder / f"build{i}", way

        for name, (program, way) in zip(builds, pool.map(build, enumerate(builds.values()))):
            programs[name] = program
            for case_name, case in cases.items():
                got = []  # the ways of rounding whose y and out the build has, bit for bit
                for other in WAYS:
                    case.out = outs[case_name][other]
                    if reduction.judge(program, folder, case_name, case)[0] is None:
                        got.append(other)
                expect(f"{name}, {case_name}", got, [other for other in WAYS if outs[case_name][other] == outs[case_name][way]])

        def refused(item):
            i, (line, _) = item
            source = folder / f"refused{i}.cu"
            source.write_text("\n" + text if line is None else text.replace(LINE, line))
            return messages(f'-DSPARKPLUG_K06_EXPERTS="{source}"', f'-DK06_SOURCE="{SWITCH}"', "-fsyntax-only")

        def messages(*options, output=False):
            includes = [reduction.ROOT / x for x in ("adapters/sparkplug", "emu", "emu/include")] + [sparkplug / reduction.CUDA / x for x in ("kernels", "shim", "include")]
            run = subprocess.run(["g++", *reduction.FLAGS, *options, "-w", *(f"-I{x}" for x in includes), LAUNCH], capture_output=True, text=True, timeout=180, env=os.environ | {"LC_ALL": "C.UTF-8"})
            return run.stdout if output else (run.returncode != 0, run.stderr)

        plain, fused = (Counter(messages(f'-DK06_SOURCE="{source}"', "-E", "-P", output=True).splitlines()) for source in (kernel, SWITCH))
        expect("lines the switch takes away", list((plain - fused).elements()), [LINE.rstrip("\n")])
        gained = [line for line in (fused - plain).elements() if "acc" in line or "sq" in line.split()]
        expect("lines of the kernel it puts there", gained, [FUSED_LINE])
        expect("lines of its own", (fused - plain).total() - len(gained), 10)
        for (name, (_, why)), (stopped, text_of) in zip(REFUSED.items(), pool.map(refused, enumerate(REFUSED.values()))):
            expect(f"refused, {name}", stopped and why in text_of, True)
        # Where fusing changes nothing, the switch must not either: all cases of tests/k06_reduce. Any NaN in out passes for
        # another, so the bits of those words are not compared
        nans = 0
        for name, make in reduction.CASES.items():
            case = make()
            (folder / f"{name}.in").write_bytes(case.input())
            expect(f"switch, tests/k06_reduce {name}", (reduction.judge(programs["switch"], folder, name, case)[0], case.changed), (None, 0))
            nans += 0 if case.flags & 1 else case.out.count(None)
        expect("switch, words of out checked only to be NaNs", nans, 717)
    print("FAIL: " + ", ".join(failed) if failed else "PASS: the emulator rounds twice, and once with the switch. On a GB10 two rows were those of one rounding")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with copies of the emulator that have one fault each. The digests of a GB10 must notice every copy, in the results meant for it and in no other.

    python3 -IB tests/wmma/falsify.py"""
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
ALL, HALF, MIXED = r"", "__half", r"__half \w+ \w+ (float __half|__half float) "
# The fault: the text of emu/include/mma.h and its replacement, and which results must differ. "any" of them, or "all".
FAULTS = {
    "rows 8 to 15 of A come after the others": ("(tall ? 8 * (word % 2)", "(tall ? 8 * (word % 2 ^ 1)", r"(16x16|32x8|8x32)x", "any"),
    "K goes the other way through the registers": ("step = tall ? word / 2 % steps : word % steps", "step = steps - 1 - (tall ? word / 2 % steps : word % steps)", r"(__half|bfloat16|tf32)", "any"),
    "columns 8 to 15 of B come first": (": 8 * (word / steps))", ": 8 * (word / steps ^ (all == 16)))", r"16x16x", "any"),
    "C has its columns 8 to 15 before its rows": ("return {g + 8 * (high % 2), 2 * t + low + 8 * (high / 2)};", "return {g + 8 * (high / 2), 2 * t + low + 8 * (high % 2)};", r"16x16x", "any"),
    "32 rows of C in another order": ("if (tile.m == 32) return {g + 8 * high, 2 * t + low};", "if (tile.m == 32) return {g + 8 * (high ^ 1), 2 * t + low};", r"32x8x16", "any"),
    "8 x 32 has the rows of A for its columns": ("if (tile.n == 32) return {2 * t + low, g + 8 * high};", "if (tile.n == 32) return {2 * t + low, g + 8 * (3 - high)};", r"8x32x16", "any"),
    "tf32 in one step": ("tile.type == Type::tf32 ? 4 : tile.k;", "tile.k;", r"tf32", "any"),
    "tf32 with the upper columns first": ("x + step * f.a_words(), y + step * f.b_words()", "x + (tile.k / k - 1 - step) * f.a_words(), y + (tile.k / k - 1 - step) * f.b_words()", r"tf32", "any"),
    "an FP16 D is cut": ("d[each * half + i] = __float2half_rn(bits<float>(sum[i]));", "d[each * half + i] = __float2half_rz(bits<float>(sum[i]));", r"__half \w+ \w+ __half float", "all"),
    "satf is lost": ("{'a', m, n, k, Of<T>::type}, satf);", "{'a', m, n, k, Of<T>::type}, false);", r"int 1$", "any"),
    "AND is XOR": ("op == experimental::bmmaBitOpXOR);", "true);", r"int 3$", "all"),
    "the default of bmma_sync is AND": ("op = experimental::bmmaBitOpXOR,", "op = experimental::bmmaBitOpAND,", r"int 2$", "all"),
    "fill_fragment has one element of 4 bits": ("0x11111111u", "1u", r"fill_fragment", "all"),
    "tf32 of a middle toward even": ("0x1000u)) & ~0x1FFFu", "0xFFFu + (x >> 13 & 1u))) & ~0x1FFFu", r"__float_to_tf32", "all"),
    "a NaN keeps being one in tf32": ("> 0x7F800000u ? 0u :", "> 0x7F800000u ? 0x400000u & ~x :", r"__float_to_tf32", "all"),
}


def fault(folder, core, name, old, new, meant, how):
    shutil.copytree(EMU, folder / "emu")
    path = folder / "emu/include/mma.h"
    text = path.read_text()
    if text.count(old) != 1:
        return f"FAIL mma.h has not one place for: {old}"
    path.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, f"-I{folder}/emu", f"-I{folder}/emu/include", f"-I{HERE}", HERE / "check.cpp", *core, "-o", folder / "check"], check=True)
    out = subprocess.run([sys.executable, "-IB", HERE / "check.py", folder / "check", "device"], capture_output=True, text=True).stdout
    wrong = {line.split(" ", 1)[1].rsplit(": a GB10 has ", 1)[0] for line in out.splitlines() if ": a GB10 has " in line}
    names = {line.split(" ", 1)[1] for line in (HERE / "gb10.txt").read_text().splitlines() if line[0] != "#"}
    want = {n for n in names if re.search(meant, n)}
    other = {n for n in wrong - want if not n.startswith("gemm")}
    if not wrong or other or (how == "all" and want - wrong):
        return f"FAIL {name}: {len(wrong)} differ, not meant {sorted(other)[:2]}, missing {sorted(want - wrong)[:2]}"
    return f"ok {name}: {len(wrong)} of {len(want)}"


def main():
    with tempfile.TemporaryDirectory(prefix="wmma-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        core = [work / f"{n}.o" for n in ("cuda_emu", "api", "mma_sync")]
        list(pool.map(lambda o: subprocess.run(["g++", *FLAGS, f"-I{EMU}", f"-I{EMU}/include", "-c", EMU / f"{o.stem}.cpp", "-o", o], check=True), core))
        jobs = []
        for i, (name, entry) in enumerate(FAULTS.items()):
            (work / str(i)).mkdir()
            jobs.append(pool.submit(fault, work / str(i), core, name, *entry))
        lines = [job.result() for job in jobs]
        print("\n".join(lines))
        sys.exit(any(line.startswith("FAIL") for line in lines))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Run check.py of the reductions and of the matches with the emulator, and with copies of it that have one fault each. Every copy must be noticed where it is meant to.
Then half of a warp reduces in the program and half in its shared library, whose names are shown, hidden, or bound to itself.

    python3 -IB tests/warp_reductions/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-lto -pthread".split()
CHECKED = "-fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
SELF = {"a mask of no lane", "a mask without the caller"}
CIRCLE = {"masks in a circle"}
# The fault: the file, its text with the replacement, the declarations with other words, and the cases that are wrong in every warp order.
FAULTS = {
    "the least int is that of the words": ("cuda_emu.cpp", "OP == Reduce::min_s32 || OP == Reduce::max_s32;", "OP == Reduce::max_s32;", {"min int"}, set()),
    "the largest int is that of the words": ("cuda_emu.cpp", "OP == Reduce::min_s32 || OP == Reduce::max_s32;", "OP == Reduce::min_s32;", {"max int"}, set()),
    "a sum begins with 1": ("cuda_emu.cpp", "    if (!any) r = v;\n", "    if (!any) r = v + (OP == Reduce::add_u32);\n", {"add unsigned"}, None),
    "xor is or": ("cuda_emu.cpp", "    else r ^= v;\n", "    else r |= v;\n", {"xor"}, set()),
    "lane 31 is left out": ("cuda_emu.cpp", "    if (!l[i]) continue;\n    const uint32_t v", "    if (!l[i] || (i == 31 && any)) continue;\n    const uint32_t v", None, None),
    "the mask is not compared": ("cuda_emu.cpp", "there = f[j]->fn == f[i]->fn && mask_of(j) == named;", "there = f[j]->fn == f[i]->fn;", set(), CIRCLE | {"other masks"}),
    "the operation is not compared": ("cuda_emu.cpp", "there = f[j]->fn == f[i]->fn && mask_of(j) == named;", "there = mask_of(j) == named;", set(),
                                      {"another operation", "the same operation on int", "the same sum on int"}),
    "a mask can be without the caller": ("cuda_builtins.h", '  if (!(mask >> (B.cur->tid.x % 32u) & 1u)) stop("the mask of a reduction does not have the calling lane");\n', "", set(), SELF),
    "a lane that has ended is waited for": ("cuda_emu.cpp", "ended |= uint32_t(f[i]->state == DONE) << i;", "ended |= 0u << i;", set(),
                                            {"a lane that has ended", "a lane that has ended, of a part", "all but one have ended", "other masks", "one call fewer",
                                             "a vote of the lanes outside the mask, which end"}),
    "a reduction orders memory": ("cuda_emu.cpp", "    f[i]->fn(lanes);\n    B.cur = nullptr;\n", "    f[i]->fn(lanes);\n    B.cur = nullptr;\n    if (races_warp_mask) races_warp_mask(f[i]->tid.x / 32u, mask);\n", set(),
                                  {"a reduction between a write and a read", "one of a part"}),
}
ALL = {f"{what} {of}" for what in ("all", "pred") for of in ("double", "float", "int", "long", "long long", "unsigned", "unsigned long", "unsigned long long")}
WIDE = {f"{what} {of}" for what in ("any", "all", "pred") for of in ("double", "long", "long long", "unsigned long", "unsigned long long")}
MATCHES = {
    "one half of 64 bits is compared": ("cuda_emu.cpp", "l[j]->in + 1, 4 * WORDS)", "l[j]->in + 1, 4)", WIDE, set()),
    "all gives the lanes that match": ("cuda_emu.cpp", "(least & mask) == mask ? mask : 0u", "(least & mask) == mask ? mask : l[i]->out[0]", ALL, {"any of one group and all of another"}),
    "pred is always set": ("cuda_builtins.h", "*pred = all != 0; ", "*pred = 1; ", {n for n in ALL if n.startswith("pred")}, {"any of one group and all of another"}),
    "any and all are one instruction": ("cuda_emu.cpp", "there = f[j]->fn == f[i]->fn && mask_of(j) == named;", "there = mask_of(j) == named;", set(), {"any and all", "32 and 64 bits"}),
}
LIBRARY = """#define CUDA_EMU_ENABLE_REDUCE_SYNC
#include "cuda_builtins.h"
#define ALL(m, v) (__reduce_add_sync(m, v) + 3u * __reduce_min_sync(m, v) + 5u * __reduce_max_sync(m, v) + 7u * unsigned(__reduce_add_sync(m, int(v))) + 11u * unsigned(__reduce_min_sync(m, int(v))) + \\
                   13u * unsigned(__reduce_max_sync(m, int(v))) + 17u * __reduce_and_sync(m, v) + 19u * __reduce_or_sync(m, v) + 23u * __reduce_xor_sync(m, v))
"""
INSIDE = LIBRARY + '__attribute__((visibility("default"))) unsigned library(unsigned m, unsigned v) { return ALL(m, v); }\n'
PROGRAM = LIBRARY + """unsigned library(unsigned m, unsigned v);
static unsigned got[64];
alignas(16) static unsigned char region[8192];
int main() {
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 64, 0, [] {
    const unsigned t = threadIdx.x, m = t < 32 ? 0xFFFFFFFFu : 0x0FF0F00Fu;
    if (m >> (t % 32) & 1) got[t] = t % 32 < 16 ? ALL(m, t * 0x9E3779B1u) : library(m, t * 0x9E3779B1u);
  });
  for (unsigned t = 0; t < 64; t++) if ((t < 32 || 0x0FF0F00Fu >> (t % 32) & 1) && got[t] != got[t & 32]) return 1;
  return !got[0] || !got[32];
}
"""


def judged(work, test, i, name, file, old, new, declarations, cases):
    folder = work / f"{test}{i}"
    shutil.copytree(EMU, folder / "emu")
    if file:
        path = folder / "emu" / file
        text = path.read_text()
        if text.count(old) != 1:
            sys.exit(f"FAIL {file} has not one place for the fault: {name}")
        path.write_text(text.replace(old, new))
    build = ["g++", *FLAGS, "-I", folder / "emu", "-I", folder / "emu/include"]
    subprocess.run([*build, *CHECKED, "-c", HERE.parent / test / "check.cpp", "-o", folder / "check.o"], check=True, timeout=300)
    subprocess.run([*build, folder / "check.o", folder / "emu/shared_races.cpp", folder / "emu/cuda_emu.cpp", "-o", folder / "check"], check=True, timeout=300)
    out = subprocess.run([sys.executable, "-IB", HERE.parent / test / "check.py", folder / "check"], capture_output=True, text=True, timeout=300).stdout
    words = set(re.findall(r"(?m)^\w+(?::\d)?: (\w+(?: \w+)*): \d+ words", out))
    wrong = re.findall(r"(?m)^WRONG (.*?), (?:legacy|ascending|descending|interleaved:3): want", out)
    ok = (words == declarations if declarations is not None else len(words) > 4) and (sorted(wrong) == sorted(4 * list(cases)) if cases is not None else bool(wrong))
    if not ok:
        sys.exit(f"FAIL {name}: want {declarations} {cases}\n{out[-3000:]}")
    print(f"ok {name}: {len(words)} declarations with other words, {len(wrong)} cases wrong", flush=True)


def shared(work, kind, options, link):
    folder = work / kind
    folder.mkdir()
    (folder / "library.cpp").write_text(INSIDE)
    (folder / "program.cpp").write_text(PROGRAM)
    build = ["g++", *FLAGS, "-I", EMU, "-I", EMU / "include"]
    subprocess.run([*build, "-fPIC", "-shared", *options, folder / "library.cpp", *link, "-o", folder / "library.so"], check=True, timeout=300)
    subprocess.run([*build, "-rdynamic", folder / "program.cpp", EMU / "cuda_emu.cpp", folder / "library.so", "-o", folder / "program"], check=True, timeout=300)
    result = subprocess.run([folder / "program"], capture_output=True, text=True, timeout=60)
    if result.returncode:
        sys.exit(f"FAIL a library, {kind}: {result.returncode} {result.stderr}")
    print(f"ok a warp meets in a program and its library, {kind}", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="reductions-") as temp, ThreadPoolExecutor(6) as pool:
        work = Path(temp)
        jobs = [pool.submit(judged, work, test, i, *entry) for test, faults in (("warp_reductions", FAULTS), ("warp_match", MATCHES))
                for i, entry in enumerate([("the emulator", None, None, None, set(), set()), *((name, *entry) for name, entry in faults.items())])]
        jobs += [pool.submit(shared, work, *entry) for entry in (("shown", [], []), ("hidden", ["-fvisibility=hidden", "-fvisibility-inlines-hidden"], []), ("symbolic", [], ["-Wl,-Bsymbolic"]))]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

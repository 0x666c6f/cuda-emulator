# SPDX-License-Identifier: Apache-2.0
"""Build races.cpp and check.cpp with copies of the emulator that have one fault each. Every copy must be noticed where it is meant to.

    python3 -IB tests/atomics/falsify.py"""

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
# The fault: the file, its text with the replacement, and what must be wrong: functions with other values, or the race cases. "in two blocks" stands for that case of all 36 functions of a block.
VALUES = {
    "atomicInc goes one too far": ("old >= v ? 0u", "old > v ? 0u", {"atomicInc"}),
    "atomicDec does not come back from above": ("old == 0u || old > v ? v", "old == 0u ? v", {"atomicDec"}),
    "atomicMin is that of the words": ("[=](T old) { return v < old", "[=](T old) { return std::make_unsigned_t<T>(v) < std::make_unsigned_t<T>(old)", {"atomicMin"}),
    "atomicMax is that of the words": ("[=](T old) { return v > old", "[=](T old) { return std::make_unsigned_t<T>(v) > std::make_unsigned_t<T>(old)", {"atomicMax"}),
    "atomicSub is the other way round": ("uint32_t(old) - uint32_t(v)", "uint32_t(v) - uint32_t(old)", {"atomicSub"}),
    "a sum of float has a NaN of the host": ("return shared ? add_rn(a, b)", "return shared ? a + b", {"atomicAdd"}),
    "global memory keeps subnormal numbers": ("flushed(add_rn(flushed(a), flushed(b)))", "add_rn(a, b)", {"atomicAdd"}),
    "global memory gives a subnormal sum": ("flushed(add_rn(flushed(a), flushed(b)))", "add_rn(flushed(a), flushed(b))", {"atomicAdd"}),
    "shared memory flushes too": ("return shared ? add_rn(a, b)", "return shared ? flushed(add_rn(a, b))", {"atomicAdd"}),
    "a sum of double in shared memory has the added NaN": ("quiet(a != a ? a : b)", "quiet(b != b ? b : a)", {"atomicAdd"}),
    "a sum of double in global memory has the NaN there": (": b != b ? b : a;", ": a != a ? a : b;", {"atomicAdd"}),
    "atomicCAS gives what it was given": ("  return compare;  //", "  return value;  //", {"atomicCAS"}),
}
DEVICE_FIRST, CAS_BLOCK = "an atomic of the device, and one of a block in another block", "an atomic of the device, and atomicCAS_block in another block"
BLOCK_FIRST = ["an atomic of a block, and one of the device in another block", "an atomic of a block, and a volatile read in another block"]
RACES = {
    "the scope of an atomic is lost": ("void races_block_atomic() { S.own_block = true; }", "void races_block_atomic() {}", ["in two blocks"] * 36 + BLOCK_FIRST + [DEVICE_FIRST, CAS_BLOCK]),
    "a block's atomic makes the next one so too": ("  if (atomic(kind)) S.own_block = false;\n", "", ["an atomic of a block, a fence, one of the device and a fence", "the scope of an atomic is not that of the next"]),
    "an atomic of a block is only looked at from its own side": ("!(n.own_block || r->own_block)", "!n.own_block", BLOCK_FIRST),
    "the shortcut forgets the scope": ("strong(n->kind) && !n->own_block && !b.mixed", "strong(n->kind) && !b.mixed", [CAS_BLOCK]),
    "a compare-and-swap always writes": ("will_write ? emu::ATOMIC_WRITE : emu::ATOMIC_READ", "emu::ATOMIC_WRITE", ["a plain read, and an atomicCAS that finds another value"]),
}


def built(folder, old, new, file):
    shutil.copytree(EMU, folder / "emu")
    path = folder / "emu" / file
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"FAIL {file} has not one place for: {old.strip()}")
    path.write_text(text.replace(old, new))
    return ["g++", *FLAGS, "-I", folder / "emu", "-I", folder / "emu/include"], folder / "emu"


def values(work, i, name, old, new, wrong):
    build, emu = built(work / f"v{i}", old, new, "atomics.h")
    subprocess.run([*build, HERE / "check.cpp", emu / "cuda_emu.cpp", emu / "api.cpp", "-o", work / f"v{i}/check"], check=True, timeout=300)
    out = subprocess.run([sys.executable, "-IB", HERE / "check.py", work / f"v{i}/check"], capture_output=True, text=True, timeout=300).stdout
    found = {re.sub("_(block|system)", "", w) for w in re.findall(r"(?m)^(atomic\w+) ", out)}
    if found != wrong:
        sys.exit(f"FAIL {name}: want {wrong}, got {found}\n{out}")
    print(f"ok {name}: {out.splitlines()[-1].rsplit(', ', 1)[-1]}", flush=True)


def races(work, i, name, old, new, wrong):
    build, emu = built(work / f"r{i}", old, new, "shared_races.cpp")
    subprocess.run([*build, *CHECKED, "-c", HERE / "races.cpp", "-o", work / f"r{i}/races.o"], check=True, timeout=300)
    subprocess.run([*build, work / f"r{i}/races.o", emu / "shared_races.cpp", emu / "cuda_emu.cpp", "-o", work / f"r{i}/races"], check=True, timeout=300)
    out = subprocess.run([work / f"r{i}/races"], capture_output=True, text=True, timeout=300).stdout
    found = [re.sub("^atomic.*_block .* in two blocks$", "in two blocks", w) for w in re.findall(r"(?m)^WRONG (.*?): want", out)]
    if sorted(found) != sorted(wrong):
        sys.exit(f"FAIL {name}: want {wrong}\n{out}")
    print(f"ok {name}: {len(found)} cases wrong", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="atomics-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        jobs = [pool.submit(values, work, i, name, *entry) for i, (name, entry) in enumerate(VALUES.items())]
        jobs += [pool.submit(races, work, i, name, *entry) for i, (name, entry) in enumerate(RACES.items())]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

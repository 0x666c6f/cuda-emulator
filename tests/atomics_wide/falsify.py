# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp or races.cpp with copies of the emulator that have one fault each. Every copy must be noticed where it is meant to.

    python3 -IB tests/atomics_wide/falsify.py"""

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
ADDS = {"atomicAdd float2, global", "atomicAdd_block float2, global", "atomicAdd_system float2, global", "atomicAdd float4, global", "atomicAdd_block float4, global", "atomicAdd_system float4, global"}
CAS = {f"atomicCAS{s} Pointer, {m}" for s in ("", "_block", "_system") for m in ("global", "shared")}
# The fault: the file, its text with the replacement, and what must be wrong. With races.cpp, the number of cases.
VALUES = {
    "a vector adds as shared memory does": ("atomics.h", "return sum(false, a, b); });", "return sum(true, a, b); });", ADDS),
    "a pair of FP16 adds its low half alone": ("atomics.h", "for (size_t i = 0; i < n; ++i) a[i] = sum_of(a[i], b[i]);", "for (size_t i = 0; i < n; i += sizeof(T) == 4 ? 2 : 1) a[i] = sum_of(a[i], b[i]);",
        {f"atomicAdd {t}, {m}" for t in ("__half2", "__nv_bfloat162") for m in ("global", "shared")}),
    "a compare-and-swap looks at 64 bits": ("atomics.h", "(old[0] == want[0] && old[1] == want[1])", "(old[0] == want[0])", CAS),
    "a compare-and-swap always writes": ("atomics.h", "const bool writes = !compare || (", "const bool writes = true || (", CAS),
    "FP16 takes subnormal numbers as zeros": ("half.h", '"atomicAdd", address, val, [](half a, half b) { return __hadd(a, b); });\n}\nstatic inline half2',
        '"atomicAdd", address, val, [](half a, half b) { return a.code & 0x7C00 ? __hadd(a, b) : b; });\n}\nstatic inline half2', {"atomicAdd __half, global", "atomicAdd __half, shared"}),
}
RACES = {
    "a vector is one access": ("atomics.h", "atomic_new(word, a, sizeof(E), n, S == BLOCK);", "atomic_new(word, a, sizeof(T), 1, S == BLOCK);", 3),
    "only the first element is seen": ("cuda_emu.cpp", "for (size_t i = 0; races_atomic && i < n; ++i) {", "for (size_t i = 0; races_atomic && i < 1; ++i) {", 2),
    "the scope is that of the first element": ("cuda_emu.cpp", "if (in_block) races_block_atomic();", "if (in_block && !i) races_block_atomic();", 1),
    "the scope is lost": ("cuda_emu.cpp", "if (in_block) races_block_atomic();", "", 6),
    "an atomicCAS always counts as a write": ("cuda_emu.cpp", "element, value != nullptr,", "element, true,", 1),
    "the race check sees the copying too": ("cuda_emu.cpp", "  Unseen() { B.cur = nullptr; }", "  Unseen() {}", 56),
}


def built(folder, file, old, new):
    shutil.copytree(EMU, folder / "emu")
    path = folder / "emu" / file
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"FAIL {file} has not one place for: {old.strip()}")
    path.write_text(text.replace(old, new))
    return ["g++", *FLAGS, "-I", folder / "emu", "-I", folder / "emu/include"], folder / "emu"


def values(work, i, name, file, old, new, wrong):
    build, emu = built(work / f"v{i}", file, old, new)
    subprocess.run([*build, HERE / "check.cpp", emu / "cuda_emu.cpp", emu / "api.cpp", "-o", work / f"v{i}/check"], check=True, timeout=300)
    out = subprocess.run([sys.executable, "-IB", HERE / "check.py", work / f"v{i}/check"], capture_output=True, text=True, timeout=300).stdout
    found = set(re.findall(r"(?m)^(.*): not the answers", out))
    if found != wrong:
        sys.exit(f"FAIL {name}: want {wrong}\n{out}")
    print(f"ok {name}: {len(found)} functions and memories", flush=True)


def races(work, i, name, file, old, new, wrong):
    build, emu = built(work / f"r{i}", file, old, new)
    subprocess.run([*build, *CHECKED, "-c", HERE / "races.cpp", "-o", work / f"r{i}/races.o"], check=True, timeout=300)
    subprocess.run([*build, work / f"r{i}/races.o", emu / "shared_races.cpp", emu / "cuda_emu.cpp", "-o", work / f"r{i}/races"], check=True, timeout=300)
    out = subprocess.run([work / f"r{i}/races"], capture_output=True, text=True, timeout=300).stdout
    found = re.findall(r"(?m)^WRONG (.*?): want", out)
    if len(found) != wrong or not found:
        sys.exit(f"FAIL {name}: want {wrong} cases, got {len(found)}: {found}")
    print(f"ok {name}: {len(found)} cases", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="wide-") as temp, ThreadPoolExecutor(4) as pool:
        work, bad = Path(temp), False
        jobs = [pool.submit(values, work, i, name, *entry) for i, (name, entry) in enumerate(VALUES.items())]
        jobs += [pool.submit(races, work, i, name, *entry) for i, (name, entry) in enumerate(RACES.items())]
        for job in jobs:
            if job.exception(): bad = True; print(job.exception())
        sys.exit(bad)


if __name__ == "__main__":
    main()

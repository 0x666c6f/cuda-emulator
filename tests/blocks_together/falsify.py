# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with the emulator, then with copies of it that have one fault each. Every copy must have exactly the number of cases wrong that it is meant to.

    python3 -IB tests/blocks_together/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
CASES = 138
# The fault, the text of cuda_emu.cpp with its replacement, and how many cases are wrong then. None of them lets a wait go on for ever.
FAULTS = [
    ("two blocks may have one region", "for (uint32_t i = 0; i < me; ++i)\n      if (regions", "for (uint32_t i = 0; false; ++i)\n      if (regions", 2),
    ("the guard is no part of a region", "reinterpret_cast<uintptr_t>(B.sm), B.sm_size + kGuard}", "reinterpret_cast<uintptr_t>(B.sm), B.sm_size}", 1),
    ("the limit counts from the start of the launch", "      shared.since = 0;\n", "", 1),
    ("a kernel has no weights", "    B.weights = launch.weights;\n", "", 1),
    ("a kernel has another launch count", "    launches = count;\n", "", 1),
    ("every launch has the same turns", "  draw(1);  // the next launch gets other turns\n", "", 1),
    ("only a block barrier passes the turn on", "if (turns && (turns->choose || !turns->draw(16)))", "if (false)", 1),
    ("the first blocks are not in the block order", "at = blocks.index(clusters, pos);", "at = instances < groups.size() ? pos : blocks.index(clusters, pos);", 1 + 3 * 3 * 2),  # and blocks run twice, with 2 and 5 of 13 at once
]


def judged(work, i, name, old, new, wrong):
    folder = work / str(i)
    shutil.copytree(EMU, folder / "emu")
    core = folder / "emu/cuda_emu.cpp"
    text = core.read_text()
    if old is not None:
        if text.count(old) != 1:
            sys.exit(f"FAIL cuda_emu.cpp has not one place for the fault: {name}")
        core.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", "-c", core, "-o", folder / "core.o"], check=True, timeout=300)
    subprocess.run(["g++", *FLAGS, folder / "core.o", work / "check.o", "-o", folder / "check"], check=True, timeout=300)
    result = subprocess.run([folder / "check"], capture_output=True, text=True, timeout=300)
    want = f"{CASES} cases, {wrong} not as declared"
    if (result.returncode, result.stdout.splitlines()[-1:]) != (int(wrong != 0), [want]):
        sys.exit(f"FAIL {name}: want {want}\n{result.stdout[-1500:]}{result.stderr}")
    print(f"ok {name}: {want}", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="blocks-together-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", "-c", HERE / "check.cpp", "-o", work / "check.o"], check=True, timeout=300)
        for job in [pool.submit(judged, work, i, *entry) for i, entry in enumerate([("the emulator", None, None, 0), *FAULTS])]:
            job.result()


if __name__ == "__main__":
    main()

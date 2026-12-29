# SPDX-License-Identifier: Apache-2.0
"""Build races.cpp with the race check, then with copies of it that have one fault each. Every copy must have exactly the cases wrong that it is meant to.

    python3 -IB tests/blocks_together/falsify_races.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O2 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-lto -pthread".split()
CHECKED = "-fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
RUNS = 9  # 2, 5 and 16 blocks, three seeds each
# These find that the block's record has no registered memory.
UNREGISTERED = {"one block after the other, before and behind", "a shared region in registered memory"}
# The fault: the file, its text with the replacement, and the kernels that are wrong then, with any number of blocks.
FAULTS = {
    "each block has a record of its own": (
        "cuda_emu.cpp", "    if (races) races_host(races);", "    if (races) races_launch();", None),
    "an update of another block ends what a block fence brings": (
        "shared_races.cpp", "        w.block.erase(std::remove_if(w.block.begin(), w.block.end(), [](const auto& b) { return !S.all->running.count(b.first); }), w.block.end());\n",
        "        w.block.clear();\n", ["a block fence, and updates of other blocks between"]),
    "a block that runs is taken for one that has ended": (
        "shared_races.cpp", "!S.all->running.count(r->block) && ", "", ["a write behind two reads, one of another block"]),
    "a page has the writes of its first block alone": (
        "shared_races.cpp", "page->block == S.block ? S.block : kSeveral;", "page->block == S.block ? S.block : page->block;", ["the same with that fence behind the start of the copy"]),
}


def judged(work, i, name, file, old, new, wrong):
    folder = work / str(i)
    shutil.copytree(EMU, folder / "emu")
    if file:
        source = folder / "emu" / file
        text = source.read_text()
        if text.count(old) != 1:
            sys.exit(f"FAIL {file} has not one place for the fault: {name}")
        source.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", folder / "emu/shared_races.cpp", folder / "emu/cuda_emu.cpp", work / "races.o", "-o", folder / "races"],
                   check=True, timeout=300)
    result = subprocess.run([folder / "races"], capture_output=True, text=True, timeout=300)
    found = re.findall(r"(?m)^WRONG (.*?)(?:, blocks \d+, seed \d+)?: want (.*?), got", result.stdout)
    if wrong is None:  # then no race between two blocks is seen, and every kernel that must stop with one runs on
        races = [n for n, want in found if want == "a data race in global memory"]
        ok = result.returncode == 1 and len(races) == 10 * RUNS + 1 and {n for n, _ in found} - set(races) == UNREGISTERED
    else:
        ok = result.returncode == int(bool(wrong)) and sorted(n for n, _ in found) == sorted(wrong * RUNS)
    if not ok:
        sys.exit(f"FAIL {name}: want {wrong}\n{result.stdout}{result.stderr}")
    print(f"ok {name}: {len(found)} cases wrong, of {result.stdout.split(' cases, ')[0].splitlines()[-1]}", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="blocks-races-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        subprocess.run(["g++", *FLAGS, *CHECKED, "-I", EMU, "-I", EMU / "include", "-c", HERE / "races.cpp", "-o", work / "races.o"], check=True, timeout=300)
        jobs = [("the race check", None, None, None, []), *((name, *entry) for name, entry in FAULTS.items())]
        for job in [pool.submit(judged, work, i, *entry) for i, entry in enumerate(jobs)]:
            job.result()


if __name__ == "__main__":
    main()

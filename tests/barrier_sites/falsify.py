# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with the emulator, then with copies of it that have one fault each. Every copy must have exactly the cases wrong that it is meant to.

    python3 -IB tests/barrier_sites/falsify.py"""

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
MET = ["two halves", "four warps", "votes, and then two halves"]
ELSEWHERE = ["one lane of a warp elsewhere", "odd lanes elsewhere"]
VOTES = ["a vote and a barrier", "a barrier and a vote", "two votes"]
# The fault: the text of cuda_emu.cpp with its replacement, and the cases that are wrong then: in each warp order without the opt-in, in each with it, and once.
FAULTS = {
    "the opt-in is the default": ("bool one_barrier = false;", "bool one_barrier = true;", MET + ELSEWHERE + ["one barrier fewer"] + VOTES, [],
                                  ["of one host thread alone", "blocks side by side, strict"]),
    "the opt-in does nothing": ("  one_barrier = on;\n", "", [], MET + ELSEWHERE + ["one barrier fewer"] + VOTES, ["blocks side by side, one barrier"]),
    "it cannot be taken back": ("  one_barrier = on;\n", "  one_barrier |= on;\n", [], [], ["taken back"]),
    "blocks side by side do not get it": ("    one_barrier = sites;\n", "", [], [], ["blocks side by side, one barrier"]),
    "a kernel can change it": ('  if (in_grid) stop("emu::one_block_barrier inside a kernel");\n', "", [], [], ["inside a kernel"]),
    "a vote meets anything": ("if (!B.cur->lane.in[0] || !fibers[0]->lane.in[0]) stop(", "if (false) stop(", [], VOTES, []),
    "a vote is only seen at thread 0": ("if (!B.cur->lane.in[0] || !fibers[0]->lane.in[0]) stop(", "if (!fibers[0]->lane.in[0]) stop(", [], ["a barrier and a vote"], []),
    "a warp can be at two places": ('      if (B.cur->barrier != fibers[t & ~31u]->barrier) stop("lanes of a warp are at different barriers");\n', "", [], ELSEWHERE, []),
    "a thread that has left is not missed": ('    if (done != 0) stop("some threads left the kernel, others wait at a barrier");\n', "", None, None, None),
}


def judged(work, i, name, old, new, strict, met, once):
    folder = work / str(i)
    folder.mkdir()
    shutil.copytree(EMU, folder / "emu")
    source = folder / "emu/cuda_emu.cpp"
    if old is not None:
        text = source.read_text()
        if text.count(old) != 1:
            sys.exit(f"FAIL cuda_emu.cpp has not one place for the fault: {name}")
        source.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", source, work / "check.o", "-o", folder / "check"], check=True, timeout=300)
    result = subprocess.run([folder / "check"], capture_output=True, text=True, timeout=300)
    found = sorted(re.findall(r"(?m)^WRONG (.*?): want ", result.stdout))
    if strict is None:  # what stops then is another check, with other words
        ok = found == sorted(f"{case}, {way}, {order}" for case, ways in (("a warp that has left", ("strict", "one barrier")), ("a lane that has left", ("strict", "one barrier")), ("one barrier fewer", ("one barrier",)))
                             for way in ways for order in ("legacy", "ascending", "descending", "interleaved:3"))
    else:
        want = [f"{case}, {way}, {order}" for way, cases in (("strict", strict), ("one barrier", met)) for case in cases for order in ("legacy", "ascending", "descending", "interleaved:3")] + once
        ok = found == sorted(want)
    if not ok or result.returncode != int(bool(found)):
        sys.exit(f"FAIL {name}\n{result.stdout}{result.stderr}")
    print(f"ok {name}: {len(found)} cases wrong", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="barrier-sites-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", "-c", HERE / "check.cpp", "-o", work / "check.o"], check=True, timeout=300)
        jobs = [("the emulator", None, None, [], [], []), *((name, *entry) for name, entry in FAULTS.items())]
        for job in [pool.submit(judged, work, i, *entry) for i, entry in enumerate(jobs)]:
            job.result()


if __name__ == "__main__":
    main()

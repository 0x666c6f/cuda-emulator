# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with the race check, then with copies of it that have one fault each. Every copy must have exactly the cases wrong that it is meant to.

    python3 -IB tests/race_fence/falsify.py"""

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
SEEDS = 3
# The fault: the text of shared_races.cpp with its replacement, and the cases that are wrong then, with each seed.
FAULTS = {
    "a block fence of the writer counts in other blocks": (
        "  if (other_blocks) mine.grid = both(mine.grid, now);", "  mine.grid = both(mine.grid, now);",
        ["a block fence of the writer", "all lanes: block fences of the writers"]),
    "a block fence of the reader counts in other blocks": (
        "const Clock seen = other_blocks ? both(mine.got_block, mine.got_grid) : mine.got_block;", "const Clock seen = both(mine.got_block, mine.got_grid);",
        ["a block fence of the reader", "all lanes: block fences of the readers"]),
    "a barrier passes no fence on": (
        "  if (!S.all->words_used) return;\n  const auto included", "  return;\n  const auto included",
        ["passed on in the block by a barrier", "all lanes: fence, barrier, count", "all lanes: the one that counts has the fence, behind the barrier",
         "a warp barrier passes the fence on", "a warp barrier of some lanes",
         "seen by one lane, cleared by another behind a barrier"]),
    "one read answers for those of later blocks": (
        "!S.all->fenced.count(r->block) && ", "", ["a store behind two reads, one of them not published"]),
    "a fence hides a copy that began before": (
        "    check_issued(t & ~31u, (t & ~31u) + 32u, 1u << (t % 32u)); // as at a barrier\n", "", ["a cp.async that began before the fence"]),
    "a flag in shared memory lasts longer than its block": (
        "reinterpret_cast<uintptr_t>(B.sm), B.sm_size)) w = S.all->words.erase(w);", "reinterpret_cast<uintptr_t>(B.sm), 0)) w = S.all->words.erase(w);",
        ["a flag in shared memory is no flag for the next block"]),
    "a flag lasts longer than its launch": ("  all.words.clear();\n", "", ["a race behind a launch with fences"]),
    "an atomic that was seen is not before the lane": (
        "a.turn <= seen(S.lanes[thread], a.tied ? a.tied : a.base)", "false",
        ["a plain store behind an atomic that was seen", "seen by one lane, cleared by another behind a barrier",
         "forty atomics seen, then all cleared", "a second atomic seen, by a lane that saw the first",
         "the first of two atomics seen, and passed on by fences"]),
    "who has seen one atomic has seen all": ("a.turn <= seen(S.lanes[thread], a.tied ? a.tied : a.base)", "seen(S.lanes[thread], a.tied ? a.tied : a.base)", ["cleared, and only the first of two atomics seen"]),
    "a barrier leaves out what was seen since the last one": (
        "S.lanes[t].recent) see(past.own(), word, turns);", "S.lanes[t].recent) (void)word, (void)turns;",
        ["seen by one lane, cleared by another behind a barrier"]),
    "only the last atomics seen are kept": ("if (mine.recent.size() >= 32u) settle(mine);", "if (mine.recent.size() >= 32u) mine.recent.clear();",
        ["forty atomics seen, then all cleared"]),
    "the first look at a word is the last": ("      last = turns;\n", "", ["a second atomic seen, by a lane that saw the first"]),
    "a long list of reads takes no more": ("    b.more.push_back(n);\n    return;", "    return;",
        ["twenty reads, and a store that is behind all but the last"]),
    "one plain read is taken for a volatile one": ("strong(n->kind) && !n->own_block && !b.mixed && ", "strong(n->kind) && !n->own_block && ",
        ["a volatile read, a plain read and an atomic"]),
    "a read looks at no atomic": ("b.updated |= writes(n->kind);", "",
        ["a plain read and an atomic", "two volatile reads, an atomic and a plain read"]),
    "shared memory is looked at behind a barrier alone": ("b.phase == uint32_t(S.phase)", "b.phase != uint32_t(S.phase)",
        ["a published word of shared memory, and one that is not", "a read and a store in shared memory, behind a barrier"]),
    "a fence is not told what it has seen before it": (
        "  if (seen) {\n", "  if (false) {\n", None),
}


def judged(work, i, name, old, new, wrong):
    folder = work / str(i)
    shutil.copytree(EMU, folder / "emu")
    source = folder / "emu/shared_races.cpp"
    text = source.read_text()
    if old is not None:
        if text.count(old) != 1:
            sys.exit(f"FAIL shared_races.cpp has not one place for the fault: {name}")
        source.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", source, work / "core.o", work / "check.o", "-o", folder / "check"], check=True, timeout=300)
    result = subprocess.run([folder / "check"], capture_output=True, text=True, timeout=300)
    found = re.findall(r"(?m)^WRONG (.*?)(?:, seed \d+)?: want (.*?), got", result.stdout)
    if wrong is None:  # then nothing is published, and every case that must run to its end by a fence stops
        ok = result.returncode == 1 and len(found) > 20 and {want for _, want in found} == {"a run to the end"}
        wrong = sorted({n for n, _ in found})
    else:
        names = sorted(n for n, _ in found)
        ok = result.returncode == int(bool(wrong)) and names in (sorted(wrong * SEEDS), sorted(wrong))
    if not ok:
        sys.exit(f"FAIL {name}: want {wrong}\n{result.stdout}{result.stderr}")
    print(f"ok {name}: {len(wrong)} cases wrong, of {result.stdout.split(' cases, ')[0].splitlines()[-1]} runs", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="race-fence-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", "-c", EMU / "cuda_emu.cpp", "-o", work / "core.o"], check=True, timeout=300)
        subprocess.run(["g++", *FLAGS, *CHECKED, "-I", EMU, "-I", EMU / "include", "-c", HERE / "check.cpp", "-o", work / "check.o"], check=True, timeout=300)
        jobs = [("the race check", None, None, []), *((name, *entry) for name, entry in FAULTS.items())]
        for job in [pool.submit(judged, work, i, *entry) for i, entry in enumerate(jobs)]:
            job.result()


if __name__ == "__main__":
    main()

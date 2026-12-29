# SPDX-License-Identifier: Apache-2.0
"""Runs check.cpp with copies of the emulator that have one fault each, in three warp orders. The cases that a fault is meant for must be wrong in each of them.

    python3 -IB tests/named_barriers/falsify.py"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, re, shutil, subprocess, sys, tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
CHECKED = "-fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
CORE, RACES = "cuda_emu.cpp", "shared_races.cpp"
# The file, a text and its replacement, and cases that must be wrong in every order..
# With ONCE it is enough in one order: a race that is hidden only when the write comes first.
ONCE = {"everybody is in order"}
FAULTS = {
    "the emulator": (None, None, None, set()),
    "threads that have ended are waited for": (CORE, "(count == kNoCount ? live : count / 32u)) continue;", "(count == kNoCount ? warps : count / 32u)) continue;", {"some_leave"}),
    "a count is not looked at": (CORE, "(count == kNoCount ? live : count / 32u)) continue;", "live) continue;", {"pairs", "three_and_one", "other_pairs", "chain"}),
    "one arrival too few": (CORE, "(count == kNoCount ? live : count / 32u)) continue;", "(count == kNoCount ? live : count / 32u) - 1u) continue;", {"full", "pairs", "chain"}),
    "__syncthreads() is a barrier of its own": (CORE, "return f.state == BLOCK && f.lane.in[0];", "return false;", {"with_syncthreads"}),
    "counts are not compared": (CORE, "if (at++ && h.count != count) {", "if (at++ && false) {", {"count_and_none"}),
    "the number of a lane is not compared": (CORE, "if ((at_named(f) ? f.lane.in[0] : 0u) != h.id) stop(", "if (false) stop(", {"the lanes of a warp at two barriers"}),
    "barrier 15 is not there": (CORE, "if (id > 15u) stop(", "if (id > 14u) stop(", {"full", "three_and_one"}),
    "a warp that looks is waited for": (CORE, "return named_go() ? GOES : MEETS;", "return MEETS;", {"a warp looks for what a pair does behind its barrier"}),
    "a warp let go from __syncthreads() gets no turn": (CORE, "--block_arrived, revived = true;", "--block_arrived;", {"warps look for what one does behind its __syncthreads(), which is their barrier 0"}),
    "everybody is in order": (RACES, "if (std::all_of(lanes.begin(), lanes.end(), [](uint32_t mask) { return mask == UINT32_MAX; })) return races_block();", "return races_block();",
                              {"written in one pair, read in the other", "handed on in the wrong order", "one warp alone", "written by a lane that ends, and not before a barrier"}),
    "nobody is in order": (CORE, "if (races_met) races_met(lanes);", "", {"written by one of a pair, read by the other", "handed on by a warp that meets both", "the lanes of one warp alone"}),
    "a warp of the pair is left out": (RACES, "return lanes[t / 32u] >> (t % 32u) & 1u; };", "return t < 32u && lanes[0] >> t & 1u; };", {"written by one of a pair, read by the other"}),
}


def run(name, folder):
    file, old, new, want = FAULTS[name]
    shutil.copytree(EMU, folder / "emu")
    if file:
        text = (folder / "emu" / file).read_text()
        if text.count(old) != 1: return f"FAIL {name}: {file} has {text.count(old)} places for the fault"
        (folder / "emu" / file).write_text(text.replace(old, new))
    include = [f"-I{folder}/emu", f"-I{folder}/emu/include"]
    subprocess.run(["g++", *FLAGS, *CHECKED, *include, "-c", HERE / "check.cpp", "-o", folder / "check.o"], check=True, timeout=300)
    subprocess.run(["g++", *FLAGS, *include, folder / "check.o", *(folder / "emu" / f for f in ("cuda_emu.cpp", "api.cpp", "shared_races.cpp")), "-o", folder / "check"], check=True, timeout=300)
    always, ever = None, set()
    for order in ("ascending", "descending", "interleaved:5"):
        said = subprocess.run([folder / "check"], capture_output=True, text=True, timeout=300, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}).stdout
        if "not as declared" not in said: return f"FAIL {name}: no end\n{said[-300:]}"
        wrong = set(re.findall(r"^WRONG (.*?): want ", said, re.M))
        always, ever = wrong if always is None else always & wrong, ever | wrong
    good = want <= (ever if name in ONCE else always) and (bool(file) or not ever)
    return f"{'ok' if good else 'FAIL'} {name}: {len(always)} cases wrong in every order" + ("" if good else f", without {sorted(want - (ever if name in ONCE else always))}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(5) as pool:
        said = list(pool.map(lambda i, name: run(name, Path(temp) / str(i)), range(len(FAULTS)), FAULTS))
    print("\n".join(said))
    sys.exit(any(not s.startswith("ok") for s in said))

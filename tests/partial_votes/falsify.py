# SPDX-License-Identifier: Apache-2.0
"""Runs check.py with copies of the emulator that have one fault each. Exactly the operations and kinds of cases that a fault touches must be wrong.

    python3 -IB tests/partial_votes/falsify.py"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil, subprocess, sys, tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
VOTES = {"__all_sync", "__any_sync", "__uni_sync", "__ballot_sync"}
KINDS, PARTS, ENDED = {"whole", "one group", "partition", "alone", "ended", "ended and idle"}, {"one group", "partition", "alone", "ended", "ended and idle"}, {"ended", "ended and idle"}
# The file, a text and its replacement, the operations, and the kinds of cases: None where only the operations are looked at.
FAULTS = {
    "the emulator": (None, None, None, set(), set()),
    "uni is all": ("cuda_emu.cpp", "yes == lanes || !yes;", "yes == lanes;", {"__uni_sync"}, None),
    "uni is none": ("cuda_emu.cpp", "yes == lanes || !yes;", "!yes;", {"__uni_sync"}, None),
    "all asks 32 lanes": ("cuda_emu.cpp", "OP == Vote::all ? yes == lanes :", "OP == Vote::all ? yes == ~0u :", {"__all_sync"}, PARTS),
    "any is all": ("cuda_emu.cpp", "OP == Vote::any ? yes != 0u :", "OP == Vote::any ? yes == lanes :", {"__any_sync"}, None),
    "a ballot counts from its lowest lane": ("cuda_emu.cpp", "OP == Vote::ballot ? yes :", "OP == Vote::ballot ? yes / (lanes & -lanes) :", {"__ballot_sync"}, None),
    "the last lane has no vote": ("cuda_emu.cpp", "yes |= l[i]->in[1] << i;", "yes |= (i < 31 ? l[i]->in[1] : 0) << i;", VOTES, None),
    "a lane that has ended is waited for": ("cuda_emu.cpp", "ended |= uint32_t(f[i]->state == DONE) << i;", "ended |= 0u << i;", None, ENDED),
    "a part is the whole": ("cuda_builtins.h", "if (mask != 0xFFFFFFFFu) return int(vote_part<ALL", "if (false) return int(vote_part<ALL", {"__all_sync", "__any_sync"}, PARTS),
}


def run(name, folder):
    file, old, new, ops, kinds = FAULTS[name]
    shutil.copytree(EMU, folder / "emu")
    if file:
        path = folder / "emu" / file
        text = path.read_text()
        if text.count(old) != 1: return f"FAIL {name}: {file} has {text.count(old)} places for the fault"
        path.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, f"-I{folder}/emu", f"-I{folder}/emu/include", HERE / "host.cpp", folder / "emu/cuda_emu.cpp", folder / "emu/api.cpp", "-o", folder / "host"], check=True, timeout=300)
    said = subprocess.run([sys.executable, "-IB", HERE / "check.py", folder / "host"], capture_output=True, text=True, timeout=300)
    wrong_ops, wrong_kinds = set(), set()
    for line in said.stdout.splitlines():
        kind = line.split(": ")[0]
        if kind not in KINDS or line.startswith(f"{kind}: right: "): continue
        names = line.rsplit(": ", 1)[1]
        wrong_kinds.add(kind)
        wrong_ops |= {"all operations"} if names == "all operations" else set(names.split(", "))
    good = (ops is None or wrong_ops == ops) and (kinds is None or wrong_kinds == kinds) and bool(said.returncode) == bool(file)
    return f"{'ok' if good else 'FAIL'} {name}: {sorted(wrong_ops)}, {sorted(wrong_kinds)}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(4) as pool:
        said = list(pool.map(lambda i, name: run(name, Path(temp) / str(i)), range(len(FAULTS)), FAULTS))
    print("\n".join(said))
    sys.exit(any(not s.startswith("ok") for s in said))

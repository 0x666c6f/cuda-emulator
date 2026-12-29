# SPDX-License-Identifier: Apache-2.0
"""Runs check.py with copies of the emulator that have one fault each. Exactly the operations and kinds of cases that a fault touches must be wrong.

    python3 -IB tests/partial_shuffles/falsify.py"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil, subprocess, sys, tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
KINDS = {"whole", "one group", "partition", "alone", "width", "past 31", "ended", "ended and idle", "sweep", "edge lanes", "own operands", "edge lanes ended"}
OWN = {"own operands", "edge lanes", "edge lanes ended"}  # the kinds where the lanes of a group have operands of their own
FIRST = "(*std::find_if(l, l + 32, [](Lane* x) { return x != nullptr; }))"


def ops(ways, types="u32 float u64 double"): return {f"__shfl{'' if w == 'index' else '_' + w}_sync:{t}" for w in ways.split() for t in types.split()}


PART, WHOLE, DOWN = "const uint32_t o = l[i]->in[1] & 31u, below", "const uint32_t o = l[i]->in[1] & 31u;\n", "const uint32_t o = l[i]->in[1] % 32u;\n"
# A text of cuda_emu.cpp and its replacement, the operations, and the kinds of cases: None where only the operations are looked at.
FAULTS = {
    "the emulator": (None, None, set(), set()),
    "one operand for a group": (PART, f"const uint32_t o = (WAY == Way::index ? l[i] : {FIRST})->in[1] & 31u, below", ops("up down xor"), OWN),
    "one operand for a whole warp, up and xor": (WHOLE, f"const uint32_t o = {FIRST}->in[1] & 31u;\n", ops("up xor", "u32 float"), {"own operands", "edge lanes ended"}),
    "one operand for a whole warp, down": (DOWN, f"const uint32_t o = {FIRST}->in[1] % 32u;\n", ops("down"), {"own operands", "edge lanes ended"}),
    "the operand of the lane that is read": ("l[i]->out[0] = read(l, from)->in[3];", "if (WAY == Way::up && at >= (l[from]->in[1] & 31u)) from = i - (l[from]->in[1] & 31u);\n    l[i]->out[0] = read(l, from)->in[3];", ops("up"), OWN),
    "the whole operand, up": (WHOLE, "const uint32_t o = KIND ? l[i]->in[1] : l[i]->in[1] & 31u;\n", ops("up", "u32 float"), None),
    "the whole operand, down": (DOWN, "const uint32_t o = l[i]->in[1];\n", ops("down"), None),
    "an index goes past its part": ("(i & ~below) | (o & below)", "o", ops("index"), None),
    "up leaves its part": ("WAY == Way::up && at >= o", "WAY == Way::up && i >= o", ops("up"), None),
    "down leaves its part": ("WAY == Way::down && i + o <= last", "WAY == Way::down && i + o <= 31u", ops("down"), None),
    "xor stays in its part": ("(i ^ o) <= last", "(i ^ o) <= last && (i ^ o) >= (i & ~below)", ops("xor"), None),
    "down stops one lane early": ("i + o <= last", "i + o < last", ops("down"), None),
    "a lane that has ended is waited for": ("ended |= uint32_t(f[i]->state == DONE) << i;", "ended |= 0u << i;", ops("index up down xor"), {"ended", "ended and idle", "edge lanes ended"}),
}


def run(name, folder):
    old, new, want_ops, want_kinds = FAULTS[name]
    shutil.copytree(EMU, folder / "emu")
    if old:
        path = folder / "emu/cuda_emu.cpp"
        text = path.read_text()
        if text.count(old) != 1: return f"FAIL {name}: cuda_emu.cpp has {text.count(old)} places for the fault"
        path.write_text(text.replace(old, new))
    subprocess.run(["g++", *FLAGS, f"-I{folder}/emu", f"-I{folder}/emu/include", HERE / "host.cpp", folder / "emu/cuda_emu.cpp", folder / "emu/api.cpp", "-o", folder / "host"], check=True, timeout=300)
    said = subprocess.run([sys.executable, "-IB", HERE / "check.py", folder / "host"], capture_output=True, text=True, timeout=300)
    wrong_ops, wrong_kinds, lines = set(), set(), []
    for line in said.stdout.splitlines():
        kind = line.split(": ")[0]
        if kind not in KINDS or line.startswith(f"{kind}: right: "): continue
        wrong_kinds.add(kind)
        names = line.rsplit(": ", 1)[1]
        wrong_ops |= ops("index up down xor") if names == "all operations" else set(names.split(", "))
    good = wrong_ops == want_ops and (want_kinds is None or wrong_kinds == want_kinds) and bool(said.returncode) == bool(old) and not (old is None and said.stderr)
    return f"{'ok' if good else 'FAIL'} {name}: {len(wrong_ops)} operations, {', '.join(sorted(wrong_kinds)) or 'no kind'}" + ("" if good else f"\n  {sorted(wrong_ops)}\n{said.stderr[-500:]}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(4) as pool:
        said = list(pool.map(lambda i, name: run(name, Path(temp) / str(i)), range(len(FAULTS)), FAULTS))
    print("\n".join(said))
    sys.exit(any(not s.startswith("ok") for s in said))

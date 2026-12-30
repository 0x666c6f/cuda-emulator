"""The matrix products of emu/mma_sync.h against a GB10. check.py PROGRAM PART

names    all spellings of the PTX ISA: which a GB10 takes, and how many registers each operand has
device   the digests in gb10.txt, of each instruction with every sparsity and scale selector
oracle   some of the same words from the rules in whole numbers (oracle.py), and wrong rules that must miss
stops    what must stop, with its words

check.py lines [CASES SEED] writes what capture.cu reads, and check.py PROGRAM digests CAPTURE the lines of gb10.txt."""
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forms
from oracle import Name, Rule, Warp

CASES, SEED, PAIRS = 144, 0, 1 << 20


def lines():
    """[(name, sparsity selector, first case, how many)]: the sixteen kinds for all, then all pairs of elements and of scales of 8 bits."""
    out = [(name, s, 0, CASES) for name, s in forms.taken()]
    dense = [name for name, n, taken in forms.names() if taken and not n]
    out += [(name, 0, PAIRS, 512) for name in dense if ".m16n8k32." in name and (".kind::" in name and ".f32." in name or name.endswith("8.s32") and "satfinite" not in name)]
    out += [(name, 0, PAIRS, 512) for name in dense if ".m16n8k16.row.col.f16.e" in name]
    return out + [(name, 0, 2 * PAIRS, 512) for name in dense if ".f32.e2m1.e2m1." in name and "block_scale" in name]


def text(rows, seed=SEED):
    return "".join(f"{name} {s} {first} {count} {seed}\n" for name, s, first, count in rows)


def run(program, part, given):
    return subprocess.run([program, part], input=given.encode(), stdout=subprocess.PIPE, check=True).stdout


def registers(program, names):
    out = run(program, "names", "".join(f"{n} 0 0 1 0\n" for n in names)).decode().splitlines()
    assert len(out) == len(names)
    return out


def names(program):
    every = forms.names()
    for (name, _, taken), line in zip(every, registers(program, [n for n, _, _ in every])):
        assert (line[0].isdigit() and "ISA" not in line) == taken, f"{name}: {line}"
        if taken:
            f = Name(name)
            size = 4 if (f.m, f.k, f.a) == (8, 4, "f16") else 1
            want = [size * f.m * f.n * f.bits(f.d), size * f.m * f.used * f.bits(f.a), size * f.n * f.k * f.bits(f.b), size * f.m * f.n * f.bits(f.c)]
            assert [int(x) * 1024 for x in line.split()] == want, f"{name}: {line}"
    wrong = ["mma.sync.m16n8k16.row.col.f32.f16.f16.f32", "mma.sync.aligned.m16n8k16.col.row.f32.bf16.bf16.f32", "mma.sync.aligned.m16n8k16.row.col.f32.f16.bf16.f32",
             "mma.sync.aligned.m16n8k16.row.col.f16.bf16.bf16.f16", "mma.sync.aligned.m16n8k16.row.col.satfinite.f32.f16.f16.f32", "mma.sync.aligned.m16n8k32.row.col.f32.e3m2.e3m2.f32",
             "mma.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32", "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor", "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32",
             "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.rz", "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.f32.e2m1.e2m1.f32.ue8m0",
             "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.f32.e2m1.e2m1.f32.ue8m0", "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.x", "mma.sync.aligned.m16k16n8.row.col.f32.f16.f16.f32",
             "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16", "tcgen05.mma.cta_group::1.kind::f16", "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32", "ldmatrix.sync.aligned.m8n8.x4.shared.b16"]
    for name, line in zip(wrong, registers(program, wrong)):
        assert not line[0].isdigit(), name
        print(f"{name}: {line}")
    print(f"{len(every)} names, {sum(t for _, _, t in every)} of them instructions of a GB10")


def by_line(program, rows, words):
    """The words of each line."""
    size, at = {n: int(x.split()[0]) for n, x in zip(dict.fromkeys(r[0] for r in rows), registers(program, list(dict.fromkeys(r[0] for r in rows))))}, 0
    for row in rows:
        yield row, words[at:at + row[3] * 128 * size[row[0]]]
        at += row[3] * 128 * size[row[0]]
    assert at == len(words)


def digests(program, words):
    return [f"{hashlib.sha256(part).hexdigest()[:16]} {name} {s} {first} {count}" for (name, s, first, count), part in by_line(program, lines(), words)]


def device(program):
    want = [line for line in (HERE / "gb10.txt").read_text().splitlines() if line and line[0] != "#"]
    words = run(program, "run", text(lines()))
    have = digests(program, words)
    assert len(want) == len(have)
    wrong = [f"{b}: a GB10 has {a.split()[0]}" for a, b in zip(want, have) if a != b]
    print("\n".join(wrong + [f"{len(want)} digests, {len(words) // 4} words, {len(wrong)} digests differ"]))
    assert not wrong


def oracle(program):
    # Of each instruction one case of any of the sixteen kinds, and one of the four that show the grid of the sum. All four for the sums of 16.
    chosen = []
    for i, (name, s) in enumerate(forms.taken()):
        chosen += [(name, s, i * 7 % 16, 1), (name, s, 16 * (1 + i % 8) + 12 + i % 4, 1)]
        chosen += [(name, s, c, 1) for c in range(28, 32) if "::mxf4" in name]
    inputs, words = run(program, "inputs", text(chosen)), run(program, "run", text(chosen))
    assert len(inputs) == 144 * 32 * len(chosen)
    # Another rule, and the kinds of cases that can tell it from the right one.
    controls = {"24 bits": (Rule(cut=24, cut4=34), (12, 13)), "26 bits": (Rule(cut=26, cut4=36), (12, 13)), "a floor one higher": (Rule(least=-132, least4=-138), (14,)),
                "a floor one lower": (Rule(least=-134, least4=-140), (14,)), "zeros count": (Rule(zeros=True), (7, 14)), "products normalized": (Rule(normalized=True), (13,)),
                "cancelled sums do not count": (Rule(cancelled=False), (13,)), "sums of 8": (Rule(group=8), (13, 14, 15)), "FP32 to nearest": (Rule(nearest=True), (12,)),
                "FP16 cut off": (Rule(toward_zero=True), (12,)), "FP64 backward": (Rule(backward=True), (13, 15))}
    missed, checked = dict.fromkeys(controls, 0), 0
    for i, ((name, s, c, _), have) in enumerate(by_line(program, chosen, words)):
        f = Name(name)
        warp = Warp(f, s, inputs[144 * 32 * i:144 * 32 * (i + 1)])
        assert have == warp.results(Rule()), f"{name}, selector {s}, case {c}"
        checked += len(have) // 4
        if f.d == "s32" or f.k == 4 and f.a == "f16":
            continue
        for what, (rule, kinds) in controls.items():
            if c % 16 in kinds and (f.a == "f64") == rule.backward and (f.packed or rule.group == 16 and rule.cancelled):
                missed[what] += warp.results(rule) != have
    print(f"{len(chosen)} cases, {checked} words equal; cases that a wrong rule misses: " + ", ".join(f"{k} {v}" for k, v in missed.items()))
    assert all(missed.values())


SCALE, METADATA, NULL, MISSING = ["mma: a scale selector that the PTX ISA leaves undefined", "mma.sp: metadata that the PTX ISA leaves undefined", "mma needs aligned nonnull fragments",
                                  "mma: metadata or scales missing, or too many operands"]
STOPS = {"host": "a warp instruction outside a running lane", "refused": "it takes ordered metadata only: mma.sp::ordered_metadata", "mixed": "the lanes of a warp are at different instructions",
         "absent": "a warp instruction this lane does not take part in", "null": NULL, "unaligned": NULL, "operands": MISSING, "scales": MISSING, "equal": METADATA, "order": METADATA, "tf32": METADATA,
         "sparsity": "mma.sp: a sparsity selector that the PTX ISA leaves undefined", "selectors": "mma: the lanes of a warp disagree on a selector", "byte": SCALE, "four": SCALE, "thread": SCALE}


def stops(program):
    for part, words in STOPS.items():
        done = subprocess.run([program, "stop", part], stderr=subprocess.PIPE, text=True)
        assert done.returncode == -6 and f"cuda_emu: {words} (" in done.stderr, f"{part}: {done.returncode} {done.stderr}"
    assert subprocess.run([program, "stop", "none"]).returncode == 0
    print(f"{len(STOPS)} calls stopped, each with its words")


if __name__ == "__main__":
    if sys.argv[1] == "lines":
        count, seed = map(int, sys.argv[2:4]) if len(sys.argv) > 2 else (0, SEED)
        print(text([(name, s, 0, count) for name, s in forms.taken()] if count else lines(), seed), end="")
    elif sys.argv[2] == "digests":
        print("\n".join(digests(sys.argv[1], Path(sys.argv[3]).read_bytes())))
    else:
        {"names": names, "device": device, "oracle": oracle, "stops": stops}[sys.argv[2]](sys.argv[1])

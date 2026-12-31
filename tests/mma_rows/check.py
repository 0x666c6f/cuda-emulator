"""ldmatrix, stmatrix and movmatrix of emu/mma_rows.h against a GB10. check.py PROGRAM PART

names    592 spellings: which a GB10 takes, and what each needs
device   the digests in gb10.txt: 64 cases of each of the 91 instructions, registers and shared memory
model    the same words from the pictures of the PTX ISA, written again here
stops    what must stop, with its words
idle     as device and model, with lanes that give no row at addresses as good as those of a row: gb10-idle.txt. Control: such lanes store there

check.py PROGRAM digests CAPTURE writes the lines of gb10.txt. check.py PROGRAM compare CAPTURE SEED says where a capture differs."""
import hashlib
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forms

TAKEN = [name for name, _, ok in forms.names() if ok]
IDLE, WRITES = 1 << 32, 1 << 33  # as in cases.h
CASES, CASE, RESULT = 64, 128 + 512 + 2048, 512 + 2048


def run(program, part, names, *seed):
    return subprocess.run([program, part, *seed], input="\n".join(names).encode(), stdout=subprocess.PIPE, check=True).stdout


def parts(words):
    assert len(words) == len(TAKEN) * CASES * RESULT
    return [words[i:i + CASES * RESULT] for i in range(0, len(words), CASES * RESULT)]


def names(program):
    every = forms.names()
    for (name, registers, ok), line in zip(every, run(program, "names", [n for n, _, _ in every]).decode().splitlines()):
        assert line[0].isdigit() == ok, f"{name}: {line}"
        assert not ok or int(line.split()[0]) == registers, f"{name}: {line}"
        assert ".x8" not in name or "writes the instruction of .x1" in line, f"{name}: {line}"
    wrong = ["ldmatrix.sync.aligned.m8n8.x3.b16", "ldmatrix.sync.m8n8.x1.b16", "ldmatrix.sync.aligned.m8n8.b16", "ldmatrix.sync.aligned.m8n8.x1.global.b16", "ldmatrix.sync.aligned.m8n8.x1.b16.b16",
             "ldmatrix.sync.aligned.m16n16.x1.trans.b8x16.b8", "stmatrix.sync.aligned.m16n8.x1.trans.b8x16.b4x16_p64", "movmatrix.sync.aligned.m8n8.x1.trans.b16", "movmatrix.sync.aligned.m8n8.trans.shared.b16", "mma.sync.aligned"]
    for name, line in zip(wrong, run(program, "names", wrong).decode().splitlines()):
        assert not line[0].isdigit(), name
    print(f"{len(every)} names, {len(TAKEN)} of them instructions of a GB10; {len(wrong)} others refused")


def digests(words):
    return [f"{hashlib.sha256(part).hexdigest()[:16]} {name}" for name, part in zip(TAKEN, parts(words))]


def device(program):
    want = [line for line in (HERE / "gb10.txt").read_text().splitlines() if line and line[0] != "#"]
    words = run(program, "run", TAKEN)
    wrong = [f"{b}: a GB10 has {a.split()[0]}" for a, b in zip(want, digests(words)) if a != b]
    print("\n".join(wrong + [f"{len(want)} digests, {len(words)} bytes, {len(wrong)} digests differ"]))
    assert len(want) == len(TAKEN) and not wrong


def compare(program, capture, seed):
    count = 0
    for name, a, b in zip(TAKEN, parts(run(program, "run", TAKEN, seed)), parts(Path(capture).read_bytes())):
        differ = sum(x != y for x, y in zip(a, b))
        count += differ
        if differ:
            print(f"{name}: {differ} bytes differ")
    print(f"{len(TAKEN) * CASES * RESULT} bytes, {count} differ")


def expected(name, case):
    """Registers and shared memory after the instruction."""
    offsets = struct.unpack_from("<32I", case)
    r = [list(struct.unpack_from("<4I", case, 128 + 16 * l)) for l in range(32)]
    shared = bytearray(case[640:])
    p = name.split(".")
    count, trans, shape = next((int(x[1]) for x in p if x in ("x1", "x2", "x4")), 1), "trans" in p, p[3]
    if p[0] == "movmatrix":
        matrix = [[r[4 * row + column // 2][0] >> 16 * (column % 2) & 0xFFFF for column in range(8)] for row in range(8)]
        for l in range(32):
            r[l][0] = matrix[2 * (l % 4)][l // 4] | matrix[2 * (l % 4) + 1][l // 4] << 16
    elif p[0] == "stmatrix":
        for k in range(count):
            for l in range(32):
                g, t = divmod(l, 4)
                if shape == "m8n8":
                    for j in range(2):
                        row, column = (2 * t + j, g) if trans else (g, 2 * t + j)
                        at = offsets[8 * k + row] + 2 * column
                        shared[at:at + 2] = struct.pack("<I", r[l][k])[2 * j:2 * j + 2]
                else:
                    for j in range(4):
                        shared[offsets[8 * k + 2 * t + j % 2] + g + 8 * (j // 2)] = r[l][k] >> 8 * j & 255
    else:
        bits, sign = (16, False) if p[-1] == "b16" else (8, False) if p[-1] == "b8" else (6, False) if p[-1] == "b6x16_p32" else (4, p[-1] == "s4")
        rows = 16 if shape == "m16n16" else 8

        def elements(lane):
            whole = int.from_bytes(shared[offsets[lane]:offsets[lane] + 16], "little")
            row = [whole >> bits * i & (1 << bits) - 1 for i in range(8 if bits == 16 else 16)]
            return [x - 16 & 255 if sign and x > 7 else x for x in row]

        for k in range(count):
            matrix = [elements(rows * k + i) for i in range(rows)]
            for l in range(32):
                g, t = divmod(l, 4)
                if bits == 16:
                    two = [matrix[2 * t + j][g] if trans else matrix[g][2 * t + j] for j in range(2)]
                    r[l][k] = two[0] | two[1] << 16
                elif rows == 16:
                    for half in range(2):
                        r[l][2 * k + half] = sum(matrix[4 * t + j][g + 8 * half] << 8 * j for j in range(4))
                else:
                    r[l][k] = sum(matrix[g][4 * t + j] << 8 * j for j in range(4))
    return b"".join(struct.pack("<4I", *x) for x in r) + bytes(shared)


def model(program):
    inputs, words = run(program, "inputs", TAKEN), parts(run(program, "run", TAKEN))
    for i, name in enumerate(TAKEN):
        for c in range(i % 4, CASES, 8):
            at = (i * CASES + c) * CASE
            assert expected(name, inputs[at:at + CASE]) == words[i][c * RESULT:(c + 1) * RESULT], f"{name}, case {c}"
    print(f"{len(TAKEN) * CASES // 8} cases equal")


def idle(program):
    want = [line for line in (HERE / "gb10-idle.txt").read_text().splitlines() if line and line[0] != "#"]
    inputs, words, control = run(program, "inputs", TAKEN, str(IDLE)), run(program, "run", TAKEN, str(IDLE)), parts(run(program, "run", TAKEN, str(IDLE | WRITES)))
    wrong = [f"{b}: a GB10 has {a.split()[0]}" for a, b in zip(want, digests(words)) if a != b]
    assert len(want) == len(TAKEN) and not wrong, "\n".join(wrong)
    unlike = 0
    for i, name in enumerate(TAKEN):
        ruled = b"".join(expected(name, inputs[at:at + CASE]) for at in range(i * CASES * CASE, (i + 1) * CASES * CASE, CASE))
        assert ruled == parts(words)[i], f"{name}: not as the pictures say"
        idle_lanes = name.startswith("stmatrix") and ".x4" not in name
        assert (control[i] != ruled) == idle_lanes, f"{name}: the control"
        unlike += idle_lanes
    print(f"{len(TAKEN)} instructions, {len(words)} bytes as on a GB10 and by the pictures; the control shows in the {unlike} that store with idle lanes")


LOAD, STORE, OUTSIDE = "ldmatrix: a row is outside shared memory or not aligned", "stmatrix: a row is outside shared memory or not aligned", "a warp instruction outside a running lane"
STOPS = {"host": OUTSIDE, "host_move": OUTSIDE, "refused": "m16n16 has .x1 and .x2", "wrong_name": "ldmatrix, stmatrix and movmatrix by the name of another instruction", "outside": LOAD, "unaligned": LOAD,
         "unaligned_small": LOAD, "unaligned_store": STORE, "mixed": "the lanes of a warp are at different instructions", "absent": "a warp instruction this lane does not take part in"}


def stops(program):
    for part, words in STOPS.items():
        done = subprocess.run([program, "stop", part], stderr=subprocess.PIPE, text=True)
        assert done.returncode == -6 and f"cuda_emu: {words} (" in done.stderr, f"{part}: {done.returncode} {done.stderr}"
    for part in ("none", "far"):
        assert subprocess.run([program, "stop", part]).returncode == 0, part
    print(f"{len(STOPS)} calls stopped, each with its words")


if __name__ == "__main__":
    program, part = sys.argv[1:3]
    if part == "digests":
        print("\n".join(digests(Path(sys.argv[3]).read_bytes())))
    elif part == "compare":
        compare(program, *sys.argv[3:5])
    else:
        {"names": names, "device": device, "model": model, "stops": stops, "idle": idle}[part](program)

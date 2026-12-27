"""The m16n8k32 s8 mma as PTX documents it and as K03 uses it: what tests/mma_s8 leaves open.

    python3 -IB tests/mma_s8_contract/check.py --sparkplug SPARKPLUG_GIT_REPOSITORY [--sanitize] [--faults] [-O LEVEL]
"""
import argparse
from array import array
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import random
import re
import resource
import signal
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = "daa208b9142bcdd594e85aae89a371ba24d63e94"
KERNELS = "crates/sparkplug-cuda/kernels/"
SOURCES = {"k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
           "k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1"}
OPCODE = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
MASK, HI, LO = 2**32 - 1, 2**31 - 1, -2**31
BIAS = 0x4B400000
SIZES = {2: 24, 3: 24, 4: 24, 6: 16, 8: 16, 12: 16, 16: 8}  # NS and warps of a block, from the launcher
CODES = [[random.Random(100 * r + k).randrange(16) for k in range(32)] for r in range(16)]
SCHEDULES = [("ascending", 1), ("descending", 2), ("seeded:7", 3)]


def require(ok, text):
    if not ok:
        raise SystemExit(f"FAIL {text}")


# ---- PTX ISA 9.5, 9.7.16.5.10: row and column of element i of a lane's fragment, elements low to high

def at_a(lane, i):
    return lane // 4 + (0 if i < 4 or 8 <= i < 12 else 8), lane % 4 * 4 + i % 4 + (0 if i < 8 else 16)


def at_b(lane, i):
    return lane % 4 * 4 + i % 4 + (0 if i < 4 else 16), lane // 4


def at_c(lane, i):
    return lane // 4 + (0 if i < 2 else 8), lane % 4 * 2 + i % 2


def signed(byte):
    return (byte ^ 128) - 128


def dense(words, special=lambda a, b, k: 0):
    """D of one warp, 32 x 4 words, from its 320 operand words."""
    a, b = [[0] * 32 for _ in range(16)], [[0] * 32 for _ in range(8)]
    for lane in range(32):
        raw = struct.pack("=6I", *words[10 * lane:10 * lane + 6])
        for i in range(16):
            r, k = at_a(lane, i)
            a[r][k] = signed(raw[i])
        for i in range(8):
            k, c = at_b(lane, i)
            b[c][k] = signed(raw[16 + i])
    out = []
    for lane in range(32):
        for i in range(4):
            r, c = at_c(lane, i)
            total = words[10 * lane + 6 + i] + sum(x * y + special(x, y, k) for k, (x, y) in enumerate(zip(a[r], b[c])))
            out.append(total & MASK)
    return out


def tile(a, b, c):
    """The operand words of a warp from three functions of the matrix coordinates."""
    words = []
    for lane in range(32):
        raw = bytes(a(*at_a(lane, i)) & 255 for i in range(16)) + bytes(b(*at_b(lane, i)) & 255 for i in range(8))
        words += struct.unpack("=6I", raw)
        words += [c(*at_c(lane, i)) & MASK for i in range(4)]
    return words


# ---- the cases

def flips():
    """A tile and its 10,240 neighbours at one bit's distance. Each expected change is written down directly."""
    rng = random.Random(136)
    a = [[rng.choice([v for v in range(-128, 128) if v]) for _ in range(32)] for _ in range(16)]
    b = [[rng.choice([v for v in range(-128, 128) if v]) for _ in range(8)] for _ in range(32)]
    c = [[rng.getrandbits(32) for _ in range(8)] for _ in range(16)]
    base = tile(lambda r, k: a[r][k], lambda k, j: b[k][j], lambda r, j: c[r][j])
    correct = dense(base)
    where = {at_c(lane, i): 4 * lane + i for lane in range(32) for i in range(4)}
    tiles, wanted = [base, base], [correct, correct]
    for lane in range(32):
        for bit in range(320):
            words, out = list(base), list(correct)
            word, inside = divmod(bit, 32)
            up = 1 if not words[10 * lane + word] >> inside & 1 else -1
            words[10 * lane + word] ^= 1 << inside
            step = up * (-128 if inside % 8 == 7 else 1 << inside % 8)
            if word < 4:
                r, k = at_a(lane, bit // 8)
                change = {(r, j): step * b[k][j] for j in range(8)}
            elif word < 6:
                k, j = at_b(lane, bit // 8 - 16)
                change = {(r, j): step * a[r][k] for r in range(16)}
            else:
                change = {at_c(lane, word - 6): up << inside}
            for place, value in change.items():
                out[where[place]] = (out[where[place]] + value) & MASK
            tiles.append(words)
            wanted.append(out)
    return tiles + [base] * 2, wanted + [correct] * 2


def pairs():
    """Every pair of signed bytes at every one of the 32 places of K."""
    def a(i, r, k):
        return ((i // 32 + 5 * k) % 16 * 16 + r) - 128

    def b(i, k, j):
        return ((i % 32 + 11 * k) % 32 * 8 + j) - 128
    for k in range(32):
        seen = {(a(i, r, k), b(i, k, j)) for i in range(512) for r in range(16) for j in range(8)}
        require(len(seen) == 65536, "the pairs are not complete")
    return [tile(lambda r, k: a(i, r, k), lambda k, j: b(i, k, j), lambda r, j: 0) for i in range(512)]


def edges():
    """Sums that end at, one before and one after the ends of int32, from both sides, and the ends of K03's range."""
    rng = random.Random(9)
    tiles = []
    for end in (HI - 1, HI, HI + 1, LO - 1, LO, LO + 1, 0, -1):
        for kind in (-128, 127, None):
            a = [[-128 if kind else rng.randrange(-128, 128) for _ in range(32)] for _ in range(16)]
            b = [[kind or rng.randrange(-128, 128) for _ in range(8)] for _ in range(32)]
            tiles.append(tile(lambda r, k: a[r][k], lambda k, j: b[k][j],
                              lambda r, j: end - sum(a[r][k] * b[k][j] for k in range(32))))
    for difference in (-15, 15):
        for byte in (-128, 127):
            tiles.append(tile(lambda r, k: difference, lambda k, j: byte, lambda r, j: BIAS - 8 * 32 * difference))
    got = {abs(dense(t)[0] - BIAS) for t in tiles[-4:]}
    require(got == {32 * 15 * 136, 32 * 15 * 119} and max(got) < 2**22, "K03's range")
    return tiles


def random_tiles(n, seed):
    rng = random.Random(seed)
    return [[rng.getrandbits(32) for _ in range(320)] for _ in range(n)]


# ---- K03

def slices(repo, folder):
    lines = {}
    for name, digest in SOURCES.items():
        data = subprocess.check_output(["git", "--no-replace-objects", "-C", repo, "show", f"{PIN}:{KERNELS}{name}"])
        require(hashlib.sha256(data).hexdigest() == digest, f"{name} is another file")
        lines[name] = data.decode().splitlines(keepends=True)
    linear, batch = lines["k03_linear.cuh"], lines["k03_batch.cu"]

    def cut(source, first, last, begins, ends):
        part = source[first - 1:last]
        require(part[0].strip().startswith(begins) and part[-1].strip().endswith(ends), f"lines {first} to {last}")
        return "".join(part)
    end = next(i for i in range(139, len(batch)) if batch[i] == "  };\n") + 1
    parts = {"constants.inc": cut(linear, 188, 196, "__device__", "}") + cut(linear, 209, 210, "__device__", "}")
             + cut(batch, 58, 60, "__device__", "}") + cut(batch, 63, 64, "constexpr", "in flight */"),
             "shared.inc": cut(batch, 98, 99, "uint32_t* bst", "* 64u);"),
             "stage.inc": cut(batch, 139, end, "auto stage", "};"),
             "multiply.inc": cut(batch, 211, 224, "const uint32_t ol", "kl, kh);")}
    for name, text in parts.items():
        (folder / name).write_text(text)
    # Which C++ value the consumer's own asm statement puts at each place of the instruction.
    asm = cut(batch, 50, 55, "__device__", "}")
    form = re.search(r'"(\S+) \{([^}]*)\}, \{([^}]*)\}, \{([^}]*)\}, \{([^}]*)\};\\n"', asm)
    values = re.findall(r'"=?r"\((\w+(?:\[\d\])?)\)', asm)
    require(form and form[1] == OPCODE and len(values) == 12, "the consumer's asm statement")
    return parts, [[values[int(v.strip("% "))] for v in form[i].split(",")] for i in range(2, 6)]


def digits(value, emax):
    """A BF16 as an integer in units of 2^(emax - 156), rounded half away from zero, in four pairs of signed hex digits."""
    e, m = value >> 7 & 255, value & 127
    m, e = (m | 128, e) if e else (m, 1)
    x = int(Fraction(m * 2**22, 2 ** (emax - e)) + Fraction(1, 2)) * (-1 if value >> 15 else 1)
    rest, out = x, []
    for _ in range(8):
        d = (rest + 8) % 16 - 8
        out.append(d)
        rest = (rest - d) // 16
    require(rest == 0, "more than eight digits")
    p = [out[2 * t] + 16 * out[2 * t + 1] for t in range(4)]
    require(sum(v * 256**t for t, v in enumerate(p)) == x, "the digit pairs")
    return p


def scale(emax, t):
    if emax > 236:
        return 0x7FC00000
    e = emax - 156 + 8 * t
    return struct.unpack("=I", struct.pack("=f", 2.0**e if e >= -149 else 0.0))[0]


def k03_case(ns, warps, number, covered):
    rng = random.Random(1000 + ns)
    rows, win, first, blocks = 2 * ns - ns % 2, 2, 1, 2
    warps = min(warps, 8)
    x = []
    for m in range(rows):
        for g in range(first + win):
            top = rng.choice([1, 2, 9, 60, 127, 150, 235, 236, 236, 237, 254]) if g else 254
            group = [rng.getrandbits(1) << 15 | max(top - rng.choice([0, 0, 1, 2, 4, 7, 12, 20, 30, 31]), 0) << 7 | rng.getrandbits(7) for _ in range(32)]
            group[rng.randrange(32)] = top << 7 | 127
            x += group if (m + g) % 13 else [0, 0x8000] * 16
    units, codes = [], []
    for _ in range(blocks * warps * win):
        i = next(number)
        zero = [(r + 8 * (i // 16)) % 16 for r in range(16)]
        code = [[(CODES[r][k] + i) % 16 for k in range(32)] for r in range(16)]
        covered.update((r // 8, k, code[r][k], zero[r]) for r in range(16) for k in range(32))
        words = [[0, 0, zero[lane // 4], zero[lane // 4 + 8]] for lane in range(32)]
        for lane in range(32):  # WEIGHT_FORMAT.md 6.2: nibble e of a lane's word, 16 columns a word
            for e in range(8):
                r, k = lane // 4 + 8 * (e // 2 % 2), 2 * (lane % 4) + e % 2 + 8 * (e // 4)
                words[lane][0] |= code[r][k] << 4 * e
                words[lane][1] |= code[r][k + 16] << 4 * e
        units.append([w for lane in words for w in lane])
        codes.append((code, zero))
    tape = struct.pack("=5I", rows, win, first, blocks, warps) + struct.pack(f"={len(x)}H", *x)
    tape += b"".join(struct.pack("=128I", *u) for u in units)
    return dict(ns=ns, rows=rows, win=win, first=first, x=x, codes=codes, tape=tape)


def k03_expected(case, fault=None):
    """The words K03 must have: bias + sum of (code - zero point) x digit pair, and the factor of each row."""
    ns, rows, win, first, x = (case[k] for k in ("ns", "rows", "win", "first", "x"))
    k_all = 32 * (first + win)
    table = {}
    for m in range(rows):
        for g in range(win):
            group = x[m * k_all + 32 * (first + g):][:32]
            emax = max(max(v >> 7 & 255 for v in group), 1)
            table[m, g] = [digits(v, emax) for v in group], [scale(emax, t) for t in range(4)]
    out = []
    for at, (code, zero) in enumerate(case["codes"]):
        diff = [[c - zero[r + 8 if fault == "zero-point" and r < 8 else r] for c in code[r]] for r in range(16)]
        for q in range(ns):
            d, f = [None] * 128, [None] * 64
            for lane in range(32):
                t = lane % 4
                for i in range(4):
                    m, r = 2 * q + i % 2, lane // 4 + 8 * (i // 2)
                    if m >= rows:
                        continue
                    pair = {1: 3, 3: 1}.get(t, t) if fault == "transpose" else t
                    column = [v[pair] for v in table[m, at % win][0]]
                    if fault == "k-steps":
                        column = [column[k ^ 16] for k in range(32)]
                    if fault == "columns":
                        column = [column[k ^ 8] for k in range(32)]
                    value = BIAS + sum(a * b for a, b in zip(diff[r], column))
                    if fault == "correction" and r >= 8:
                        value += 8 * (sum(diff[r]) - sum(diff[r - 8]))
                    d[4 * lane + i] = value & MASK
                    f[2 * lane + i % 2] = table[m, at % win][1][t]
            out += d + f
    return out


K03_FAULTS = {  # one edit of a consumer line each
    "zero-point": ("multiply.inc", "ol = (128u - zl)", "ol = (128u - zh)"),
    "k-steps": ("multiply.inc", "b.x, b.y", "b.y, b.x"),
    "correction": ("multiply.inc", "8 * ones[2]", "8 * ones[0]"),
    "transpose": ("stage.inc", ("bs[16] =", "bs[48] ="), ("bs[ 48] =", "bs[16] =")),
    "columns": ("stage.inc", ("= xw[0];", "= xw[4];"), ("= xw[ 4];", "= xw[0];")),
}
HEADER_FAULTS = {  # one edit of emu/mma_s8.h each
    "one byte pair at one K": [("uint32_t(a[row][k] * b[col][k])", "uint32_t(a[row][k] * b[col][k] - (k == 17 && a[row][k] == -128 && b[col][k] == -127))")],
    "saturate at the first overflow only": [("out[j] = sum;", "out[j] = sum == 0x80000000u && in_positive(lanes[lane]->in[6 + j]) ? 0x7fffffffu : sum;"),
                                            ("inline int byte(", "inline bool in_positive(uint32_t c) { return c < 0x80000000u; }\ninline int byte(")],
    "D cleared before A and B are read": [("memcpy(in + 6, c, 16);", ""), ("memcpy(in, a, 16);", "memcpy(in + 6, c, 16);\n  memset(d, 0, 16);\n  memcpy(in, a, 16);")],
    "B may be misaligned": [("!s8_detail::valid(b)", "!b")],
}


def edited(text, changes):
    for old, new in changes:
        require(text.count(old) == 1, f"a fault's text: {old}")
        text = text.replace(old, new)
    return text


# ---- running

class Bench:
    def __init__(self, folder, args):
        self.folder, self.flags = folder, ["g++", "-std=c++17", f"-O{args.O}", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
                                           "-fno-extern-tls-init", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                                           "-Wno-unknown-pragmas", "-Wno-unused-function"]
        if args.sanitize:
            self.flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        self.objects = [folder / "cuda_emu.o", folder / "api.o"]
        jobs = [self.start("-c", ROOT / "emu" / (o.stem + ".cpp"), "-o", o) for o in self.objects]
        self.finish(jobs)

    def start(self, *command, first=()):
        include = [f"-I{p}" for p in (*first, self.folder, ROOT / "emu", ROOT / "emu/include")]
        return subprocess.Popen([*self.flags, *include, *command], stderr=subprocess.PIPE, text=True)

    @staticmethod
    def finish(jobs):
        for job in jobs:
            text = job.communicate(timeout=100)[1]
            require(job.returncode == 0, text)

    def program(self, source, name, first=()):
        exe = self.folder / name
        return exe, self.start(HERE / source, *self.objects, "-o", exe, first=first)


def run(exe, *args, tape=b"", order="ascending"):
    env = {"PATH": os.environ["PATH"], "SPARKPLUG_EMU_BLOCK_ORDER": order}
    return subprocess.run([str(exe), *map(str, args)], input=tape, capture_output=True, timeout=60, env=env)


def results(exe, mode, tiles, warps=1, seed=1, place=0, order="ascending"):
    tape = array("I", [len(tiles)])
    for t in tiles:
        tape.extend(t)
    done = run(exe, mode, warps, seed, place, tape=tape.tobytes(), order=order)
    require(done.returncode == 0 and not done.stderr and len(done.stdout) == 512 * len(tiles) + 8, f"{mode}: {done.returncode} {done.stderr[:300]}")
    return array("I", done.stdout[:-8]), done.stdout[-8:]


def same(what, got, wanted, unit=128):
    for i, (x, y) in enumerate(zip(got, wanted, strict=True)):
        if x != y and y is not None:
            raise SystemExit(f"FAIL {what}: unit {i // unit} word {i % unit} is {x:08x}, not {y:08x}")


def flat(rows):
    return [v for r in rows for v in r]


def aborts(done, text):
    return done.returncode == -signal.SIGABRT and not done.stdout and done.stderr.startswith(f"cuda_emu: {text} (".encode())


POINTER = "mma_s8 needs aligned nonnull fragments"
ABSENT = "a warp instruction this lane does not take part in"
OTHER = "the lanes of a warp are at different instructions"


def refusals():
    calls = {("pointer", p, o): POINTER for p in range(4) for o in (1, 2, 3)}
    calls.update({("wrapper", 0, o): POINTER for o in (1, 2, 3)})
    calls["host", 0, 0] = "mma_s8 outside a running fiber"
    for lane in range(32):
        calls["leave", lane, 0] = calls["barrier", lane, 0] = ABSENT
        calls["syncwarp", lane, 0] = calls["fp16", lane, 0] = OTHER
    return calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparkplug", required=True, type=Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("-O", default="2", choices="0123")
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="mma-s8-contract-") as temp:
        folder = Path(temp)
        parts, operands = slices(args.sparkplug, folder)
        bench = Bench(folder, args)
        (probe, one), (k03, two) = bench.program("probe.cpp", "probe"), bench.program("k03.cpp", "k03")
        bench.finish([one, two])

        tiles, wanted = flips()
        same("flip", results(probe, "dot", tiles)[0], flat(wanted))
        print(f"ok {len(tiles) - 4} single bits of A, B and C, each changes exactly the words the fragment maps name")
        every = pairs()
        every_wanted = flat(map(dense, every))
        same("pairs", results(probe, "dot", every)[0], every_wanted)
        print("ok 65536 byte pairs at each of 32 places of K")
        ends = edges()
        ends_wanted = flat(map(dense, ends))
        require({HI - 1, HI, HI + 1, LO + 1 & MASK, 0, MASK} <= set(ends_wanted), "the ends of int32")
        same("edges", results(probe, "dot", ends)[0], ends_wanted)
        print(f"ok {len(ends)} tiles at the ends of int32 and of K03's range")

        some = random_tiles(24, 5)
        some_wanted = flat(map(dense, some))
        traces = set()
        for order, seed in SCHEDULES:
            for warps in (1, 2, 3):
                got, trace = results(probe, "dot", some, warps, seed, order=order)
                same(f"{order}, {warps} warps", got, some_wanted)
                traces.add(trace)
        require(len(traces) == 9, "two schedules were the same")
        print("ok 24 random tiles in 9 different schedules, 1 to 3 warps a block")
        for place in range(-4, 11):
            same(f"D at word {place}", results(probe, "alias", some, place=place)[0], some_wanted)
        print("ok D at 15 places before, over and after the words of A, B and C, no other word changed")

        place_of = {**{f"a[{i}]": i for i in range(4)}, "b0": 4, "b1": 5, "c_lo": 6, "c_hi": 8}
        require(operands[0] == [f"d[{i}]" for i in range(4)], "the order of D in the consumer's asm")
        order = [place_of[v] for v in operands[1] + operands[2] + operands[3]]
        as_asm = [[t[10 * lane + w] for lane in range(32) for w in order] for t in some]
        same("wrapper", results(probe, "wrapper", some)[0], flat(map(dense, as_asm)))
        print(f"ok the emulator's wrapper has the operands of the consumer's asm: {operands[1:]}")

        calls = refusals()
        require(run(probe, "refuse", "none", 0, 0).returncode == 0, "the call without a fault")
        for call, text in calls.items():
            done = run(probe, "refuse", *call)
            require(aborts(done, text), f"{call}: {done.returncode} {done.stderr[:200]}")
        print(f"ok {len(calls)} refusals with their message, and the same call without a fault returns")

        def k03_same(what, exe, case, expected):
            done = run(exe, case["ns"], tape=case["tape"])
            require(done.returncode == 0 and not done.stderr, f"{what}: {done.returncode} {done.stderr[:300]}")
            same(what, array("I", done.stdout), expected, 192)
        covered, number = set(), iter(range(10**6))
        cases = [k03_case(ns, warps, number, covered) for ns, warps in SIZES.items()]
        require(len(covered) == 2 * 32 * 256, "code and zero point pairs")
        for case in cases:
            expected = k03_expected(case)
            k03_same(f"NS {case['ns']}", k03, case, expected)
            seen = [v - BIAS for i, v in enumerate(expected) if i % 192 < 128 and v is not None]
            print(f"ok K03 staging and multiply, NS {case['ns']}, {case['rows']} rows: {len(seen)} integers from {min(seen)} to {max(seen)}")
        print("ok every code with every zero point at every place of K, in both halves of a tile")

        if args.faults:
            jobs = []
            header = (ROOT / "emu/mma_s8.h").read_text()
            for i, (name, changes) in enumerate(HEADER_FAULTS.items()):
                private = folder / f"header{i}"
                private.mkdir()
                (private / "mma_s8.h").write_text(edited(header, changes))
                jobs.append((name, *bench.program("probe.cpp", f"bad-header{i}", [private])))
            for i, (name, (file, old, new)) in enumerate(K03_FAULTS.items()):
                private = folder / f"k03{i}"
                private.mkdir()
                swap = [(old, new)] if isinstance(old, str) else list(zip(old, new))
                (private / file).write_text(edited(parts[file], swap))
                jobs.append((name, *bench.program("k03.cpp", f"bad-k03{i}", [private])))
            bench.finish([job for *_, job in jobs])
            exe = {name: path for name, path, _ in jobs}
            names = list(HEADER_FAULTS)

            bad = flat(dense(t, lambda a, b, k: -(k == 17 and a == -128 and b == -127)) for t in every)
            same(names[0], results(exe[names[0]], "dot", every)[0], bad)
            wrong = {names[0]: sum(x != y for x, y in zip(bad, every_wanted))}
            bad = [HI if w == HI + 1 and t[10 * (i // 4) + 6 + i % 4] <= HI else w for t in ends for i, w in enumerate(dense(t))]
            same(names[1], results(exe[names[1]], "dot", ends)[0], bad)
            wrong[names[1]] = sum(x != y for x, y in zip(bad, ends_wanted))
            for place in range(-4, 11):  # C is still read first here: only words of A and B under D are lost
                bad = flat(dense([0 if place <= i % 10 < min(place + 4, 6) else w for i, w in enumerate(t)]) for t in some)
                same(names[2], results(exe[names[2]], "alias", some, place=place)[0], bad)
                wrong[names[2]] = wrong.get(names[2], 0) + sum(x != y for x, y in zip(bad, some_wanted))
            missed = {call for call, text in calls.items() if not aborts(run(exe[names[3]], "refuse", *call), text)}
            require(missed == {("pointer", 2, o) for o in (1, 2, 3)}, f"{names[3]}: {missed}")
            wrong[names[3]] = len(missed)
            for name in K03_FAULTS:
                count = 0
                for case in cases:
                    bad = k03_expected(case, name)
                    k03_same(name, exe[name], case, bad)
                    count += sum(x != y for x, y in zip(bad, k03_expected(case)))
                wrong[name] = count
            require(all(wrong.values()), f"a fault without effect: {wrong}")
            for name, count in wrong.items():
                print(f"ok fault '{name}' gives exactly the {count} wrong {'returns' if name == names[3] else 'words'} predicted")
    print("PASS")


if __name__ == "__main__":
    main()

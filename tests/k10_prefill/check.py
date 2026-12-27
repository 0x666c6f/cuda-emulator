# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged K10 (gdp_prefill) on the CPU against an independent scalar oracle, for the windows and
geometries whose kernels use no approximate instruction. The others must stop and give no number.

    python3 tests/k10_prefill/check.py SPARKPLUG_GIT_REPOSITORY [--prefetch-only]

Exit 0: all cases match, all refusals refuse, the fused kernel stops, and all faults are found. Exit 1: anything else."""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import re
import signal
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import oracle  # beside this file

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ADAPTER = ROOT / "adapters/sparkplug"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off".split()
# Blob and SHA-256 at Sparkplug daa208b9142bcdd594e85aae89a371ba24d63e94.
PINS = {
    "kernels/common.cuh": ("2c79fd93b7a66a3aaa7be7acba1f725ba1280df0", "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0"),
    "kernels/spk_l2hint.cuh": ("6953fb429aea760860ea70a050d0a502f9552d68", "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35"),
    "include/sparkplug_cuda.h": ("53dc3b5d568a7fd207349b98ce138fe1fef57589", "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e"),
    "shim/rt_internal.h": ("d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0", "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02"),
    "kernels/k09_gdp.cuh": ("410ab80770f44d2c351c0dc2cea232f9e29c0f01", "205a380f2b6d955268df9871a74360b50c4cf2b835ee794fa5feb014f1ad3387"),
    "kernels/k10_prefill.cu": ("d045427724d28a8f7d3411e45ca24404b7148d78", "309c7095d09d9fa7af924f97b4d44d3280d429ac2d1943831dd0e74bf0221526"),
}
UNSUPPORTED, INVALID = 2, 4
BUFFERS = U, X, DECAY_BETA, CONV, DECAY_PARAMS, O_NORM, BITMAP, OUT, RECORDS, RING, CHECKPOINTS = range(11)
SLOT = 11
FILL16, FILL32 = b"\x77\x77", struct.pack("<f", -7.0)
SEEDS = 1, 2, 3          # of the order in which threads run
BOUND = 1e-5             # of an FP32 value in the ordinary cases, relative to the largest of its vector
SLACK = 1e-6             # of the norm in FP32, relative
SHORT = "k_gdp_prep k_gdp_scan"                                 # under 16 rows
ROWS = "k_gdp_gates k_gdp_prep_rows k_gdp_scan_rows k_gdp_norm"  # 16 rows or more
PLAIN = "k_gdp_gates k_gdp_prep_rows k_gdp_scan"                 # the same, a geometry or alignment outside k_gdp_scan_rows


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}".rstrip())
    print("ok", what, flush=True)


def f32s(values):
    return struct.pack(f"<{len(values)}f", *values)


def is_bf16(x):
    raw = struct.pack("<f", x)
    return struct.unpack("<f", raw)[0] == x and raw[:2] == b"\0\0"


def bf16s(values):
    raw = f32s(values)
    if any(raw[0::4]) or any(raw[1::4]):
        raise oracle.Inexact("an input is not BF16")
    return b"".join(raw[i + 2:i + 4] for i in range(0, len(raw), 4))


def split(flat, n):
    return [list(flat[i:i + n]) for i in range(0, len(flat), n)]


class Case:
    """Inputs as numbers. Channels are in the kernel's order: every head's q, then every k_j, then every v_j."""

    def __init__(self, name, op, route, seed, heads, dk, dv, nh, d, rows, start, ring, grid=None, skew=()):
        self.name, self.op, self.route, self.rng = name, op, route, random.Random(seed)
        self.heads, self.dk, self.dv, self.nh, self.d, self.rows, self.start = heads, dk, dv, nh, d, rows, start
        self.entries, self.ring_in, self.ring_out = ring
        self.grid, self.skew = grid, dict(skew)  # grid: the checkpoint bitmap, or None for a null pointer
        self.ch = heads * (dk + nh * (dk + dv))
        self.offset, self.state = 16, heads * dv * dk * 4
        self.stride = self.offset + self.state + self.ch * 6 + 12
        self.koff = (nh + 4) & ~3
        self.voff, self.rech = self.koff + nh * dk, self.koff + nh * (dk + dv) + dk
        self.seed, self.null, self.args = 1, (), {}
        (self.exact_inputs if op is oracle.Exact else self.ordinary_inputs)()

    def channels(self, hh):
        """The first channel and the length of each of a head's vectors: q, k_0 .., v_0 .."""
        dk, dv, nh, k0 = self.dk, self.dv, self.nh, self.heads * self.dk
        v0 = k0 * (1 + nh)
        return ([(hh * dk, dk)] + [(k0 + (hh * nh + j) * dk, dk) for j in range(nh)]
                + [(v0 + (hh * nh + j) * dv, dv) for j in range(nh)])

    # ---- inputs

    def exact_inputs(self):
        """Numbers for which FP32 has one answer: every gate, vector, state and gated read is on target."""
        rng, some, op, dk, nh = self.rng, self.rng.choice, oracle.Exact, self.dk, self.nh
        self.S = [[[some((-1, 1)) * rng.randint(1, 16) / 4 for _ in range(dk)] for _ in range(self.dv)] for _ in range(self.heads)]
        want = [[0.0] * self.ch for _ in range(self.rows)]  # each channel after its convolution, before SiLU
        targets = [[0.0] * self.rows for _ in range(self.heads * (1 + nh))]
        self.gate = [[] for _ in range(self.rows)]
        self.a_log = [0.0 if hh % 2 == 0 else -128.0 for hh in range(self.heads)]
        self.dt_bias = [3.0 if hh % 2 == 0 else -2.0 for hh in range(self.heads)]

        def hot():  # the squares of one or four values of 32 add up to a power of four
            at = rng.sample(range(dk), some((1, 1, 1, 4)))
            return [32.0 if i in at else float(some((0, 0, -112))) for i in range(dk)]

        for hh in range(self.heads):
            S, parts = copy.deepcopy(self.S[hh]), self.channels(hh)
            for r in range(self.rows):
                for _ in range(1000):  # a token whose sums do not round, after the tokens before it
                    decay = some((-123, -123, -123, 122)) if hh % 2 == 0 else rng.randint(-4, 4)
                    betas = [some((24, 30, 24, 0, -112)) for _ in range(nh)]
                    raw = [hot() for _ in range(1 + nh)] + [[float(some((0, -112, 20, 24, 28, 36, 40))) for _ in range(self.dv)]
                                                            for _ in range(nh)]
                    gate = [float(some((32, 64, 24, 20, 0, -112))) for _ in range(self.dv)]
                    done = [[oracle.silu(op, t) for t in vector] for vector in raw]
                    units = [oracle.unit(op, vector) for vector in done[:1 + nh]]
                    trial = copy.deepcopy(S)
                    try:
                        oracle.advance(op, trial, op.decay(self.a_log[hh], decay + self.dt_bias[hh]), [op.sigmoid(t) for t in betas],
                                       units[1:], done[1 + nh:], [t / math.sqrt(dk) for t in units[0]], gate)
                        break
                    except oracle.Inexact:
                        pass
                else:
                    raise oracle.Inexact("no exact token found")
                S = trial
                targets[hh][r] = decay
                for j, t in enumerate(betas):
                    targets[self.heads + hh * nh + j][r] = t
                for (at, n), vector in zip(parts, raw):
                    want[r][at:at + n] = vector
                self.gate[r] += gate

        # Raw inputs and weights that lead there. A channel's inputs are the three before the window, then one a row.
        self.taps, self.conv = [], []
        for c in range(self.ch):
            for _ in range(20000):
                scale = some((0.5, 1, 2))
                w = [some((-1, 0, 1)) * scale for _ in range(3)] + [some((-1, 1)) * scale]
                taps = [4.0 * rng.randint(-8, 8) for _ in range(3)]
                for r in range(self.rows):
                    taps.append((want[r][c] - sum(t * wi for t, wi in zip(taps[r:], w))) / w[3])
                if (w[0] != w[2] or self.rows > 4) and all(map(is_bf16, taps)):
                    break
            else:
                raise oracle.Inexact("no raw inputs found")
            self.taps.append(taps)
            self.conv.append(w)
        # Each row of x has a coordinate of its own, which sets a gate for that row alone: from the last eighth of x, the one
        # before it and so on, so that no segment of the kernels' sum can be left out.
        part, own = max(self.d // 8, 64 if self.d > 448 else 0), []
        for r in range(self.rows):
            at = (7 - r) % 8 * part
            own.append(some([i for i in range(at, min(at + part, self.d)) if i not in own]))
        self.x = [[float(i == own[r]) if i in own else float(rng.randint(-1, 1)) for i in range(self.d)] for r in range(self.rows)]
        self.gates = []
        for target in targets:
            w = [0.0 if i in own else float(rng.randint(-1, 1)) for i in range(self.d)]
            for at, xr, t in zip(own, self.x, target):
                w[at] = t - sum(a * b for i, (a, b) in enumerate(zip(w, xr)) if i not in own)
            self.gates.append(w)
        self.o_norm = [some((-1, 1)) * rng.randint(128, 255) / 128 for _ in range(self.heads * self.dv)]

    def ordinary_inputs(self):
        """Random numbers in the curves' bends. Head 0 is small enough for both norms' epsilons to matter."""
        rng = self.rng

        def bf16(size, mean=0.0):
            return struct.unpack("<f", b"\0\0" + struct.pack("<f", rng.gauss(mean, size))[2:])[0]

        def many(n, size, mean=0.0):
            return [bf16(size, mean) for _ in range(n)]

        self.S = [[[oracle.fp32(rng.gauss(0, 1)) for _ in range(self.dk)] for _ in range(self.dv)] for _ in range(self.heads)]
        size = [1.0] * self.ch
        for at, n in self.channels(0):
            size[at:at + n] = [2.0 ** -12] * n
        self.taps = [many(3 + self.rows, s) for s in size]
        self.gate = [many(self.dv, 0.01) + many((self.heads - 1) * self.dv, 1) for _ in range(self.rows)]
        self.x = [many(self.d, 1) for _ in range(self.rows)]
        self.conv = [many(4, 1) for _ in range(self.ch)]
        self.gates = [many(self.d, 1.5 / math.sqrt(self.d)) for _ in range(self.heads * (1 + self.nh))]
        self.a_log, self.dt_bias = many(self.heads, 0.5, -2), many(self.heads, 1)
        self.o_norm = many(self.heads * self.dv, 1)

    # ---- the format of launch.cpp

    def record(self, S, window):
        """The mixer's share of a ring entry or a checkpoint, between bytes that are nobody's."""
        return b"\x3C" * self.offset + f32s(sum(sum(S, []), [])) + bf16s(sum(window, [])) + b"\x3C" * 12

    def encode(self):
        other = lambda e: b"".join(struct.pack("<f", 100 * e + i % 97) for i in range((self.stride + 3) // 4))[:self.stride]
        ring = [other(e + 1) for e in range(self.entries)]
        ring[self.ring_in % self.entries] = self.record(self.S, [t[:3] for t in self.taps])
        n = self.rows * self.heads
        grid = self.grid or 0
        self.before = {OUT: FILL16 * (n * self.dv), RECORDS: FILL32 * (n * self.rech), RING: b"".join(ring),
                       CHECKPOINTS: b"\x3C" * (self.stride * (bin(grid).count("1") + 1))}
        u = [[t[3 + r] for t in self.taps] + self.gate[r] for r in range(self.rows)]
        data = {U: bf16s(sum(u, [])), X: bf16s(sum(self.x, [])), DECAY_BETA: bf16s(sum(self.gates, [])),
                CONV: bf16s(sum(self.conv, [])), DECAY_PARAMS: bf16s(self.a_log + self.dt_bias), O_NORM: bf16s(self.o_norm),
                BITMAP: struct.pack("<QQ", grid & (1 << 64) - 1, grid >> 64), **self.before}
        args = dict(heads=self.heads, dk=self.dk, dv=self.dv, nh=self.nh, d=self.d, rows=self.rows, offset=self.offset,
                    start=self.start, ring_in=self.ring_in, ring_out=self.ring_out, entries=self.entries, stride=self.stride)
        args.update(self.args)
        null = set(self.null) | ({BITMAP} if self.grid is None else set())
        return (struct.pack("<14I", *args.values(), sum(1 << i for i in null), self.seed)
                + b"".join(struct.pack("<II", self.skew.get(i, 0), len(data[i])) + data[i] for i in BUFFERS))

    # ---- what the published contract says is in memory afterwards

    def expected(self):
        """The records' numbers by head and row, and the states to store: ring entry and checkpoints."""
        saved = {}  # checkpoint index by row
        for r in range(self.rows):
            position = self.start + r + 1
            bit = position // 64 - self.start // 64 - 1
            if position % 64 == 0 and bit < 128 and (self.grid or 0) >> bit & 1:
                saved[r] = bin(self.grid & (1 << bit) - 1).count("1")
        want = dict(rows={}, states={r: [] for r in {*saved, self.rows - 1}}, saved=saved)
        for hh in range(self.heads):
            S, (q, *kv) = copy.deepcopy(self.S[hh]), self.channels(hh)
            of = lambda table, part: table[part[0]:part[0] + part[1]]
            each = lambda table, parts: [of(table, p) for p in parts]
            k, v = kv[:self.nh], kv[self.nh:]
            first, mine = self.heads + hh * self.nh, slice(hh * self.dv, (hh + 1) * self.dv)
            tokens = oracle.prefill(self.op, S, of(self.taps, q), each(self.taps, k), each(self.taps, v), [g[mine] for g in self.gate],
                                    of(self.conv, q), each(self.conv, k), each(self.conv, v), self.x, self.gates[hh],
                                    self.gates[first:first + self.nh], self.a_log[hh], self.dt_bias[hh])
            for r, token in enumerate(tokens):
                want["rows"][hh, r] = token
                if r in want["states"]:
                    want["states"][r].append(copy.deepcopy(S))
        return want


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def bytes(self, n):
        self.at += n
        if self.at > len(self.data):
            raise ValueError("the output ends early")
        return self.data[self.at - n:self.at]

    def word(self):
        return struct.unpack("<I", self.bytes(4))[0]


def decode(reader):
    got = dict(status=reader.word(), kept=reader.word())
    got["said"], got["route"] = (reader.bytes(reader.word()).decode().strip() for _ in range(2))
    return {**got, **{i: reader.bytes(reader.word()) for i in (OUT, RECORDS, RING, CHECKPOINTS)}}


def compare(case, want, got, stats):
    """The first difference, or None. Every byte of the four buffers K10 writes is accounted for."""
    if (got["status"], got["said"]) != (0, ""):
        return f"status {got['status']} {got['said']!r}"
    if got["route"] != case.route:
        return f"it launched {got['route']}"
    if not got["kept"]:
        return "a guard or an input changed"
    exact, dv, stride = case.op is oracle.Exact, case.dv, case.stride
    after = {i: bytearray(got[i]) for i in (OUT, RECORDS, RING, CHECKPOINTS)}

    def take(buffer, at, n):
        """What is at a place that may change. The original goes there, so that the rest compares as a whole."""
        seen = bytes(after[buffer][at:at + n])
        after[buffer][at:at + n] = case.before[buffer][at:at + n]
        return seen

    def wrong(buffer, at, values, what):
        """Bits in the exact cases, else a distance relative to the vector's largest number."""
        seen = take(buffer, at, 4 * len(values))
        stats["values"] += len(values)
        if exact:
            return None if seen == f32s(values) else what
        far = [abs(s - w) for s, w in zip(struct.unpack(f"<{len(values)}f", seen), values)]
        off = max(far, key=lambda t: (t != t, t)) / max(map(abs, values))  # a NaN is the farthest
        stats["off"] = max(stats["off"], off)
        return None if off <= BOUND else f"{what} is {off:.1e} off"

    for (hh, r), (e, betas, ks, vs, q, reads) in want["rows"].items():
        base, where = (hh * case.rows + r) * case.rech, f"head {hh} row {r}: "
        y = struct.unpack_from(f"<{dv}f", got[RECORDS], (base + case.voff) * 4)
        # The gated read takes the place of v_0.
        for at, values, what in [(0, [e], "decay"), *((1 + j, [b], f"beta {j}") for j, b in enumerate(betas)),
                                 *((case.koff + j * case.dk, k, f"k {j}") for j, k in enumerate(ks)), (case.voff, reads, "gated read"),
                                 *((case.voff + j * dv, v, f"v {j}") for j, v in enumerate(vs) if j), (case.rech - case.dk, q, "q")]:
            bad = wrong(RECORDS, (base + at) * 4, values, where + what)
            if bad:
                return bad
        # The norm is judged on the kernel's own gated reads, which were just compared.
        allowed = oracle.normed(y, case.o_norm[hh * dv:(hh + 1) * dv], SLACK)
        seen = struct.unpack(f"<{dv}H", take(OUT, (r * case.heads + hh) * dv * 2, dv * 2))
        stats["out"] += dv
        stats["ties"] += sum(len(a) > 1 for a in allowed)
        if not all(s in a for s, a in zip(seen, allowed)):
            return where + "out"
    stores = [(RING, case.ring_out % case.entries, case.rows - 1)] + [(CHECKPOINTS, k, r) for r, k in want["saved"].items()]
    for buffer, index, r in stores:
        what, base = f"{'ring entry' if buffer == RING else 'checkpoint'} {index}: ", index * stride + case.offset
        for hh, S in enumerate(want["states"][r]):
            for a, row in enumerate(S):
                bad = wrong(buffer, base + (hh * dv + a) * case.dk * 4, row, f"{what}state of head {hh}, row {a}")
                if bad:
                    return bad
        window = bf16s(sum((t[r + 1:r + 4] for t in case.taps), []))
        if take(buffer, base + case.state, len(window)) != window:
            return what + "conv window"
        stats["states"] += 1
    for buffer, what in {OUT: "out", RECORDS: "records", RING: "ring", CHECKPOINTS: "checkpoints"}.items():
        if after[buffer] != case.before[buffer]:
            return f"a write to the {what} outside what the window owns"
    return None


def cases():
    E, D = oracle.Exact, oracle.Double
    # name, arithmetic, kernels, seed, heads, dk, dv, nh, d, rows, start, (ring entries, in, out), bitmap, bytes off alignment
    return [
        Case("exact: one row, eight segments", E, SHORT, 4, 1, 64, 2, 1, 496, 1, 0, (2, 0, 1)),
        Case("exact: 12 rows into the entry they start from, grid at row 1", E, SHORT, 1, 2, 16, 4, 2, 32, 12, 62, (3, 4, 1), 1),
        Case("exact: 20 rows, grid at row 7", E, ROWS, 1, 2, 16, 8, 2, 64, 20, 120, (3, 2, 3), 1),
        Case("exact: 17 rows, eight segments, a grid position nobody asked for", E, PLAIN, 1, 2, 16, 4, 1, 496, 17, 60, (2, 1, 0), 2),
        Case("ordinary: 15 rows, 128 keys, 32 values, 3 updates, one short of the grid", D, SHORT, 1, 2, 128, 32, 3, 64, 15, 48, (2, 0, 1), 1),
        Case("ordinary: 140 rows, two of three grid positions", D, ROWS, 1, 2, 32, 8, 4, 64, 140, 60, (2, 1, 1), 0b101),
        Case("ordinary: 16 rows, 128 keys, 32 values, 2 updates", D, ROWS, 1, 2, 128, 32, 2, 62, 16, 0, (2, 0, 1)),
        Case("ordinary: 18 rows, one thread a state row, 5 updates, grid at row 0", D, PLAIN, 1, 2, 8, 40, 5, 64, 18, 63, (2, 0, 1), 1),
        Case("ordinary: 16 rows, 128 keys, 32 values, 3 updates, u off a word", D, PLAIN, 1, 1, 128, 32, 3, 64, 16, 7, (2, 0, 1),
             None, {U: 2}),
    ]


def fused():
    """What the production geometry takes from 16 rows on: k_gdp_prep_scan."""
    return Case("fused", oracle.Double, None, 1, 1, 128, 32, 3, 64, 16, 7, (2, 0, 1))


def refusals():
    """Calls K10 must turn down before it launches anything: the change, the status and the message."""
    odd = "K10: key dimension {}, value dimension {} or state alignment is outside what the kernel handles".format
    unaligned = "K10: d_model {} is odd, or x, decay_beta or the conv weights are not aligned for word loads".format
    null = {name: (dict(null=(i,)), INVALID, "K10: null buffer") for name, i in
            {"no u": U, "no x": X, "no out": OUT, "no gates": DECAY_BETA, "no conv": CONV, "no decay parameters": DECAY_PARAMS,
             "no output norm": O_NORM, "no slot": SLOT}.items()}
    empty = {f"{k} = 0": (dict(args={k: 0}), INVALID, "K10: empty geometry") for k in ("rows", "heads", "dk", "dv", "nh", "d")}
    return {
        **empty, **null,
        "no records": (dict(null=(RECORDS,)), INVALID,
                       "K10: the CUDA mixer needs the records scratch (heads × rows × record floats)"),
        "a key dimension of 12": (dict(args=dict(dk=12)), UNSUPPORTED, odd(12, 4)),
        "three threads a row": (dict(args=dict(dk=24)), UNSUPPORTED, odd(24, 4)),
        "64 threads a row": (dict(args=dict(dk=512)), UNSUPPORTED, odd(512, 4)),
        "more than 1024 threads": (dict(args=dict(dv=513)), UNSUPPORTED, odd(16, 513)),
        "a ring offset off a word": (dict(args=dict(offset=18)), UNSUPPORTED, odd(16, 4)),
        "records off a word": (dict(skew={RECORDS: 2}), UNSUPPORTED, odd(16, 4)),
        "an odd d_model": (dict(args=dict(d=31)), UNSUPPORTED, unaligned(31)),
        "x off a word": (dict(skew={X: 2}), UNSUPPORTED, unaligned(32)),
        "gates off a word": (dict(skew={DECAY_BETA: 2}), UNSUPPORTED, unaligned(32)),
        "conv off a double word": (dict(skew={CONV: 4}), UNSUPPORTED, unaligned(32)),
    }


K, G, C = "kernels/k10_prefill.cu", "kernels/k09_gdp.cuh", "kernels/common.cuh"
# One wrong thing in a copy of the sources each: its text and the replacement.
FAULTS = {
    "prep: a gate's last segment left out": [(K, "for (uint32_t k = 1; k < kPrepWarps; k++) tot", "for (uint32_t k = 1; k < kPrepWarps - 1u; k++) tot")],
    "gates: a gate's last segment left out": [(K, "for (uint32_t m = 1; m < kPrepWarps; m++) tot", "for (uint32_t m = 1; m < kPrepWarps - 1u; m++) tot")],
    "gates: the betas in reverse": [(K, "0u : 1u + (ri - p.heads) % p.nh;", "0u : p.nh - (ri - p.heads) % p.nh;")],
    "prep: no epsilon in the L2 norm": [(K, "rinv_s = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));", "rinv_s = 1.0f / sqrtf(ss);")],
    "prep_rows: no epsilon in the L2 norm": [(K, "const float rinv = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));", "const float rinv = 1.0f / sqrtf(ss);")],
    "the convolution's inputs shifted by one": [(K, "siluf(conv4(gdp_tap(p, win, i, r), gdp_tap(p, win, i, r + 1u), gdp_tap(p, win, i, r + 2u),",
                                                "siluf(conv4(gdp_tap(p, win, i, r + 1u), gdp_tap(p, win, i, r + 2u), gdp_tap(p, win, i, r),")],
    "ReLU for SiLU": [(C, "return x * sigmoidf(x);", "return fmaxf(x, 0.0f);")],
    "a decay without softplus": [(G, "log1pf(expf(t))", "t")],
    "scan: the state's part added": [(K, "__fmul_rn(__fsub_rn(rec[p.voff + j * p.dv + arow], sk)", "__fmul_rn(__fadd_rn(rec[p.voff + j * p.dv + arow], sk)")],
    "scan: no decay": [(K, "const float e = rec[0];", "const float e = 1.0f;")],
    "scan_rows: every update with the first beta": [(K, "__fsub_rn(v[j], sk), beta[j])", "__fsub_rn(v[j], sk), beta[0])")],
    "scan_rows: every block takes the first rows of the state": [(K, "arow = half * hrows + brow;", "arow = brow;")],
    "scan_rows: a token into the stage before its own": [(K, "float* dst = sm + (t % kScanStages) * rw;", "float* dst = sm + ((t + 7u) % kScanStages) * rw;")],
    "scan_rows: no wait for a token's copies": [(K, "cp_wait<kScanStages - 2>();", "cp_wait<kScanStages>();")],
    "scan_rows: no barrier behind the wait": [(K, "__syncthreads(); /* token r is in;", "/* token r is in;")],
    "scan_rows: the gated read of the wrong token": [(K, "ys[((r - 1u) & 1u) * hrows + a];", "ys[(r & 1u) * hrows + a];")],
    "the read without 1/sqrt(dk)": [(K, "p.qscale = 1.0f / sqrtf((float)p.dk);", "p.qscale = 1.0f;")],
    "a checkpoint at its bit, not its rank": [(K, "return p.ckpt + (uint64_t)k * g.stride", "return p.ckpt + (uint64_t)bit * g.stride")],
    "the grid one position late": [(K, "(p.start_position / 64u + 1u) * 64u;", "(p.start_position / 64u + 2u) * 64u;")],
    "a window stored newest first": [(K, "    w[k] = idx == 1u", "    w[2u - k] = idx == 1u")],
    "a short window with the inputs before it swapped": [(K, "idx == 1u ? s1 : idx == 2u ? s2 :", "idx == 1u ? s2 : idx == 2u ? s1 :")],
    "the source window overwritten before it is read": [(K, "    const uint16_t s1 = swin[", "    gdp_put_window(p, last, i, p.rows - 1u, swin[(uint64_t)i * 3u + 1u], swin[(uint64_t)i * 3u + 2u]);\n    const uint16_t s1 = swin[")],
    "scan_rows: half of the windows' channels": [(K, "half * blockDim.x + tid, gridDim.y * blockDim.x);", "half * blockDim.x + tid, 2u * gridDim.y * blockDim.x);")],
    "no epsilon in the RMS norm": [(K, "__fadd_rn(ss / (float)p.dv, 1e-5f)", "(ss / (float)p.dv)")],
    "a sum for the mean in the RMS norm": [(K, "ss / (float)p.dv", "ss")],
}
# The exact cases sit where these curves are flat, so an ordinary one has to find a fault in them.
CURVES = {"prep: no epsilon in the L2 norm", "prep_rows: no epsilon in the L2 norm", "ReLU for SiLU", "a decay without softplus",
          "no epsilon in the RMS norm"}

TRAP = "an instruction the emulator does not have"
PREFETCH = 'asm volatile("prefetch.global.L2 [%0];" ::"l"(line));'
# The PTX of k_gdp_prep_scan, each statement stopping the process by name in a copy.
NAMED = [(K, PREFETCH, 'emu::stop("PTX prefetch.global.L2");'),
         (C, 'asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));', 'emu::stop("PTX rcp.approx.ftz.f32");'),
         (C, 'asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));', 'emu::stop("PTX rsqrt.approx.ftz.f32");'),
         (C, 'asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * c.ex));', 'emu::stop("PTX ex2.approx.ftz.f32");')]
SILU = (K, "y[i][t] = silu_in_range(in[i][t]);", "y[i][t] = siluf(in[i][t]);")
RINV = "rinv[t] = rcp_in_range(sqrt_in_range(ss[t]));"
# What stops the fused kernel, and what would next if that were there. No copy gets past the last: none gives a number.
CHAIN = [
    ("prefetch.global.L2", NAMED),
    ("rcp.approx.ftz.f32", [(K, PREFETCH, ";"), *NAMED[1:]]),
    ("rsqrt.approx.ftz.f32", [(K, PREFETCH, ";"), SILU, *NAMED[1:]]),
    ("rcp.approx.ftz.f32", [(K, PREFETCH, ";"), SILU, (K, RINV, RINV.replace("sqrt_in_range(", "sqrtf(")), *NAMED[1:]]),
]


def compile_in(crate, source, program, objects):
    includes = [f"-I{p}" for p in (ADAPTER, crate / "kernels", crate / "include", ROOT / "emu/include", ROOT / "emu")]
    return subprocess.run([str(a) for a in ("g++", *FLAGS, *includes, source, *objects, "-o", program)],
                          capture_output=True, text=True, timeout=600, env={**os.environ, "LC_ALL": "C"})


def play(program, case):
    """Runs a case in a process of its own: its result, or what went wrong."""
    result = subprocess.run([str(program)], input=struct.pack("<I", 1) + case.encode(), capture_output=True, timeout=300)
    if result.returncode or result.stderr:
        return None, f"exit {result.returncode} {result.stderr.decode(errors='replace').strip()[:200]}{' and output' if result.stdout else ''}"
    reader = Reader(result.stdout)
    got = decode(reader)
    return (got, None) if reader.at == len(result.stdout) else (None, "output left over")


def blank():
    return dict(values=0, out=0, ties=0, states=0, off=0.0)


def materialize(repo, crate):
    for path, (blob, digest) in PINS.items():
        result = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", blob], capture_output=True, timeout=30)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != digest:
            sys.exit(f"FAIL {path}: the repository does not have the pinned blob {blob}")
        (crate / path).parent.mkdir(parents=True, exist_ok=True)
        (crate / path).write_bytes(result.stdout)
    print(f"ok {len(PINS)} pinned files, unchanged")


def controls(case, want, got):
    """Results that differ from a right one in one place: the comparison must name it."""
    def edit(buffer, at, new):
        data = bytearray(got[buffer])
        data[at:at + len(new)] = new
        return {**got, buffer: bytes(data)}

    state = case.ring_out % case.entries * case.stride + case.offset
    second = (case.voff + 1) * 4  # of a vector: a maximum that starts with a number must not lose the NaN behind it
    first = struct.unpack("<H", got[OUT][:2])[0]
    return {
        "a NaN among the gated reads": (edit(RECORDS, second, f32s([math.nan])), "gated read"),
        "a NaN in the state": (edit(RING, state + 4, f32s([math.nan])), "state of head 0, row 0"),
        "an output one BF16 step away": (edit(OUT, 0, struct.pack("<H", first ^ 1)), "row 0: out"),
        "an output of the other sign": (edit(OUT, 0, struct.pack("<H", first ^ 0x8000)), "row 0: out"),
        "a write to the records' padding": (edit(RECORDS, (1 + case.nh) * 4, b"\1"), "a write to the records"),
        "a write behind the state in the ring": (edit(RING, state + case.stride - case.offset - 1, b"\0"), "a write to the ring"),
        "a write behind the last checkpoint": (edit(CHECKPOINTS, len(got[CHECKPOINTS]) - 1, b"\0"), "a write to the checkpoints"),
        "another route": ({**got, "route": PLAIN}, "it launched"),
        "a changed input": ({**got, "kept": 0}, "a guard or an input changed"),
    }


def prefetch_probe(crate, out, objects):
    # The PTX trap macros cannot evaluate GNU asm operands. Bind only the exact
    # statement in this pinned temporary copy, leaving common.cuh untouched.
    path = crate / K
    original = path.read_bytes()
    text = original.decode()
    need(text.count(PREFETCH) == 1 and text.splitlines()[585].strip() == PREFETCH, "exact K10 L2 hint and operand")
    replacement = "(k == 3u ? record_range : u_range).hint(line);"
    staged = text.replace(PREFETCH, replacement).encode()
    binary = out / "checked"
    path.write_bytes(staged)
    try:
        built = compile_in(crate, HERE / "launch.cpp", binary, ["-DCHECK_PREFETCH_L2", *objects])
        need(built.returncode == 0, f"checked K10 staged SHA-256 {hashlib.sha256(staged).hexdigest()}", built.stderr)
    finally:
        path.write_bytes(original)
    empty = subprocess.run([binary], input=struct.pack("<I", 1) + fused().encode(), capture_output=True, timeout=300,
                           env={**os.environ, "K10_TEST_EMPTY_RANGES": "1"})
    need(empty.returncode == -signal.SIGABRT and not empty.stdout and
         empty.stderr.startswith(b"cuda_emu: prefetch.global.L2: outside the bound global buffer "),
         "empty ranges stop at the hint, rejecting a skipped prefetch", str(empty.stderr))
    expected = 'PTX "rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y)'
    for seed in SEEDS:
        case = fused()
        case.seed = seed
        _, wrong = play(binary, case)
        need(wrong and re.fullmatch(rf"exit {-signal.SIGABRT} cuda_emu: {re.escape(expected)} "
                                    r"\(block 0\.0\.0, thread \d+, warp [4-7], lane \d+\)", wrong),
             f"checked prefetch, no output, seed {seed}: {expected}", wrong)


def main():
    focused = sys.argv[2:] == ["--prefetch-only"]
    if len(sys.argv) != 2 and not (len(sys.argv) == 3 and focused):
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k10-prefill-") as temp:
        out = Path(temp)
        crate = out / "good/crates/sparkplug-cuda"
        materialize(sys.argv[1], crate)
        objects = []  # the core and the adapter's runtime do not see K10: their objects serve every copy
        for source in (ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp", ADAPTER / "runtime.cpp"):
            objects.append(out / f"{source.stem}.o")
            built = compile_in(crate, source, objects[-1], ["-c"])
            need(built.returncode == 0, f"{source.name} builds", built.stderr)
        program = out / "k10"
        built = compile_in(crate, HERE / "launch.cpp", program, objects)
        need(built.returncode == 0, "the unchanged K10 builds and links", built.stderr)

        prefetch_probe(crate, out, objects)
        if focused:
            _, wrong = play(program, fused())
            need(wrong and re.fullmatch(rf"exit {-signal.SIGABRT} cuda_emu: {TRAP} \(block .*\)", wrong),
                 "default raw PTX still traps without output", wrong)
            return

        table = cases()
        expected = [c.expected() for c in table]
        for number, (case, want) in enumerate(zip(table, expected), 1):
            for case.seed in SEEDS:
                stats = blank()
                got, wrong = play(program, case)
                wrong = wrong or compare(case, want, got, stats)
                if wrong:
                    sys.exit(f"FAIL {case.name}, seed {case.seed}: {wrong}")
            print(f"ok case {number}, {case.name}: {stats['out']} outputs ({stats['ties']} next to a tie), {stats['states']} stored states, "
                  f"{stats['values']} FP32 values " + ("to the bit" if case.op is oracle.Exact else f"at most {stats['off']:.1e} off")
                  + f"; {case.route}", flush=True)
            case.seed = 1

        case, want = table[5], expected[5]
        got, wrong = play(program, case)
        for name, (other, message) in controls(case, want, got).items():
            said = compare(case, want, other, blank())
            need(said and message in said, f"the comparison sees {name}", str(said))

        for name, (change, status, message) in refusals().items():
            case = copy.copy(table[1])
            for key, value in change.items():
                setattr(case, key, value)
            got, wrong = play(program, case)
            if wrong:
                sys.exit(f"FAIL the refusal of {name}: {wrong}")
            untouched = got["kept"] and got["route"] == "" and all(got[i] == case.before[i] for i in case.before)
            need((got["status"], got["said"]) == (status, message) and untouched, f"refused, nothing launched or written: {name}", str(got)[:300])

        def changed(name, edits):
            """A copy of the sources with these edits, built. Returns the program, or what went wrong."""
            copy_of = out / name / "crates/sparkplug-cuda"
            for path in PINS:
                (copy_of / path).parent.mkdir(parents=True, exist_ok=True)
                (copy_of / path).write_bytes((crate / path).read_bytes())
            for path, old, new in edits:
                text = (copy_of / path).read_text()
                if text.count(old) != 1:
                    return None, f"FAIL {path} has {text.count(old)} places for: {old}"
                (copy_of / path).write_text(text.replace(old, new))
            built = compile_in(copy_of, HERE / "launch.cpp", out / name / "k10", objects)
            return out / name / "k10", f"FAIL the copy does not build: {built.stderr}" if built.returncode else None

        # The fused kernel: the unchanged one stops with the emulator's own message, and gives no output.
        def stops(at, message):
            got, wrong = play(at, fused())
            return bool(wrong and re.fullmatch(rf"exit {-signal.SIGABRT} cuda_emu: {re.escape(message)} \(block .*", wrong)
                        and not wrong.endswith("and output")), str(wrong or got["route"])

        need(*(lambda r: (r[0], "stops, no output: the unchanged k_gdp_prep_scan", r[1]))(stops(program, TRAP)))
        for i, (name, edits) in enumerate(CHAIN):
            at, wrong = changed(f"chain{i}", edits)
            if wrong:
                sys.exit(wrong)
            ok, said = stops(at, f"PTX {name}")
            need(ok, f"stops, no output: k_gdp_prep_scan at {name}" + (", with the instructions before it out of the way" if i else ""), said)
        # The only places in these sources that reach an approximate instruction: none is outside the fused kernel.
        text = (crate / K).read_text()
        start, end = text.index("k_gdp_prep_scan(GdpP p) {"), text.index("SpkStatus launch_prefill(")
        code = re.sub(r"/\*.*?\*/", lambda m: " " * len(m[0]), text, flags=re.S)
        uses = [m.start() for m in re.finditer(r"_in_range\(|clamp_tanh\(|\basm\b", code)]
        shared = (crate / G).read_text()
        need(len(uses) == 4 and all(start < u < end for u in uses) and "clamp_tanh" not in code
             and not re.search(r"_in_range\(|clamp_tanh|\basm\b", shared),
             "no other K10 kernel names rcp_in_range, sqrt_in_range, silu_in_range, clamp_tanh (ex2.approx) or PTX of its own", str(uses))

        def broken(item):
            i, (name, edits) = item
            program, wrong = changed(f"fault{i}", edits)
            if wrong:
                return name, wrong
            found = []
            for number, (template, want) in enumerate(zip(table, expected), 1):
                case = copy.copy(template)  # encode() leaves `before` in it
                got, wrong = play(program, case)
                if wrong:
                    return name, f"FAIL {case.name}: it stopped, which is not the difference looked for: {wrong}"
                wrong = compare(case, want, got, blank())
                if wrong:
                    found.append((number, wrong))
            if not any(table[number - 1].op is oracle.Double or name not in CURVES for number, _ in found):
                return name, f"FAIL not found: {found}"
            return name, f"cases {' '.join(str(number) for number, _ in found)}; {found[0][1]}"

        with ThreadPoolExecutor(4) as pool:
            for name, found in pool.map(broken, enumerate(FAULTS.items())):
                need(not found.startswith("FAIL"), f"found: {name} ({found})", found)
    print(f"K10: {len(table)} synthetic CPU cases. k_gdp_prep_scan, the production route from 16 rows on, did not run. "
          "No device parity and no production coverage.")


if __name__ == "__main__":
    main()

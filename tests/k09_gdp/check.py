# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged K09 (gdp_decode) on the CPU against an independent scalar oracle.

    python3 tests/k09_gdp/check.py SPARKPLUG_GIT_REPOSITORY

Exit 0: all cases match, all refusals refuse, all faults are found, and PTX and load
paths behave as listed. Exit 4: the core lacks a primitive K09 needs, and no
case ran. Exit 1: anything else."""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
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
# blob and SHA-256. The last two are not in adapters/sparkplug/source.sha256.
PINS = {
    "kernels/common.cuh": ("2c79fd93b7a66a3aaa7be7acba1f725ba1280df0", None),
    "kernels/spk_l2hint.cuh": ("6953fb429aea760860ea70a050d0a502f9552d68", None),
    "include/sparkplug_cuda.h": ("53dc3b5d568a7fd207349b98ce138fe1fef57589", None),
    "shim/rt_internal.h": ("d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0", None),
    "kernels/k09_gdp.cuh": ("410ab80770f44d2c351c0dc2cea232f9e29c0f01",
                            "205a380f2b6d955268df9871a74360b50c4cf2b835ee794fa5feb014f1ad3387"),
    "kernels/k09_decode.cu": ("da8062482b687ba0ce302e93d4825184e9cd8b56",
                              "5d771f407941fcb61c3053a308b34925d9bff6c7ba911654a9448ec1fed7019a"),
}
NEEDS = {"atomicOr": "SPARKPLUG_EMU_ATOMIC_OR_U32", "cudaLaunchKernelEx": "emu/launch_ex.h"}
UNSUPPORTED, INVALID, NUMERIC_FAULT = 2, 4, 4
U, X, OUT, DECAY_BETA, CONV, DECAY_PARAMS, O_NORM, RECORDS = range(8)
NONE = 99
FILL16, FILL32 = b"\x77\x77", struct.pack("<f", -7.0)
MARGIN = 2e-5  # of a BF16 tie, relative
BOUND = 2e-6   # FP32 against FP64, relative to a head's largest value
ROOMS = 0, 2   # spk_launch, and spk_launch_alone through cudaLaunchKernelEx
SEEDS = 1, 2, 3


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}")
    print("ok", what, flush=True)


def f32s(values):
    return struct.pack(f"<{len(values)}f", *values)


def bf16s(values):
    """Values that BF16 holds exactly."""
    raw = f32s(values)
    if any(raw[0::4]) or any(raw[1::4]):
        raise oracle.Inexact("an input is not BF16")
    return b"".join(raw[i + 2:i + 4] for i in range(0, len(raw), 4))


def is_bf16(x):
    raw = struct.pack("<f", x)
    return struct.unpack("<f", raw)[0] == x and raw[:2] == b"\0\0"


class Case:
    """Inputs as numbers. Channels are in the kernel's order: every head's q, then every k_j, then every v_j."""

    def __init__(self, name, op, seed, heads, dk, dv, nh, d, rows, entries, factor=0):
        self.name, self.op, self.rng = name, op, random.Random(seed)
        self.heads, self.dk, self.dv, self.nh, self.d, self.rows, self.factor = heads, dk, dv, nh, d, rows, factor
        self.entries = [dict(zip(("position", "base", "commit", "ring"), e)) for e in entries]
        self.ch = heads * (dk + nh * (dk + dv))
        self.offset, self.state = 16, heads * dv * dk * 4
        self.stride = self.offset + self.state + self.ch * 6 + 12
        self.room, self.seed, self.null, self.skewed, self.skew, self.args = 0, 1, NONE, NONE, 0, {}
        (self.exact_inputs if op is oracle.Exact else self.ordinary_inputs)()

    def channels(self, hh):
        """The first channel and the length of each of a head's vectors."""
        dk, dv, nh, k0 = self.dk, self.dv, self.nh, self.heads * self.dk
        v0 = k0 * (1 + nh)
        return ([("q", hh * dk, dk)] + [(("k", j), k0 + (hh * nh + j) * dk, dk) for j in range(nh)]
                + [(("v", j), v0 + (hh * nh + j) * dv, dv) for j in range(nh)])

    # ---- inputs

    def fill_rings(self, state, tap):
        for e in self.entries:
            e["S"] = [[state() for _ in range(self.state // 4)] for _ in range(e["ring"])]
            e["window"] = [[tap() for _ in range(self.ch * 3)] for _ in range(e["ring"])]

    def place_records(self, kh, v, e):
        """Records for as many rows as a step may have to replay, over the garbage in their entries."""
        for entry in self.entries if self.factor else ():
            for back in range(min(entry["commit"], entry["ring"] - 1)):
                for hh in range(self.heads):
                    record = sum((kh() for _ in range(self.nh)), []) + [v() for _ in range(self.nh * self.dv)] + [e()]
                    at = hh * self.dv * self.dk
                    entry["S"][(entry["base"] - back) % entry["ring"]][at:at + len(record)] = record

    def exact_inputs(self):
        """Dyadic numbers for which the oracle has one answer: every gate, vector and gated read is on target."""
        rng, rows, E = self.rng, self.rows, len(self.entries)
        some = rng.choice

        def hot(n, value):
            at = rng.sample(range(self.dk), n)
            return [value if i in at else 0 for i in range(self.dk)]

        self.fill_rings(lambda: some((-1, 1)) * rng.randint(1, 16) / 4, lambda: float(rng.randint(-8, 8)))
        self.place_records(lambda: hot(1, 1.0) if rng.random() < 0.5 else hot(4, 0.5), lambda: float(rng.randint(-8, 8)),
                           lambda: some((0.5, 1.0)))
        # What each channel is to be after its convolution, before SiLU.
        want = [[[0.0] * self.ch for _ in range(rows)] for _ in range(E)]
        for entry in want:
            for row in entry:
                for hh in range(self.heads):
                    for name, at, n in self.channels(hh):
                        if name[0] == "v":
                            row[at:at + n] = [some((0, -112, 20, 23, 28, 33, 40)) for _ in range(n)]
                        else:  # the squares of 1 or 4 values of 32 add up to a power of four
                            row[at:at + n] = [t or some((0, 0, -112)) for t in hot(some((1, 1, 1, 4)), 32)]
        self.conv, self.u = [], [[[0.0] * self.ch for _ in range(rows)] for _ in range(E)]
        for c in range(self.ch):
            while True:
                w = [some((-1, 1)) * some((0.5, 1, 2)) for _ in range(4)]
                fits = w[0] != w[2]
                for e, entry in enumerate(self.entries):
                    taps = entry["window"][entry["base"]][c * 3:c * 3 + 3]
                    for r in range(rows):
                        new = (want[e][r][c] - sum(t * wi for t, wi in zip(taps, w))) / w[3]
                        self.u[e][r][c] = new
                        fits = fits and is_bf16(new)
                        taps = taps[1:] + [new]
                if fits:
                    break
            self.conv.append(w)
        for entry in self.u:
            for row in entry:
                row += [float(some((32, 64, 24, 20, 32, 64, 0, -112))) for _ in range(self.heads * self.dv)]
        # Each row of x has a coordinate of its own, which sets a gate for that row alone.
        own = rng.sample(range(self.d), E * rows)
        self.x = [[[float(i == own[e * rows + r]) if i in own else float(rng.randint(-1, 1)) for i in range(self.d)]
                   for r in range(rows)] for e in range(E)]
        self.a_log = [0.0 if hh % 2 == 0 else -128.0 for hh in range(self.heads)]
        self.dt_bias = [3.0 if hh % 2 == 0 else -2.0 for hh in range(self.heads)]

        def gate(target):
            while True:
                w = [0.0 if i in own else rng.randint(-2, 2) / 2 for i in range(self.d)]
                for i, at in enumerate(own):
                    w[at] = target() - sum(a * b for a, b in zip(w, self.x[i // rows][i % rows]) if a and b)
                if all(is_bf16(t) for t in w):
                    return w

        self.gates = [gate(lambda: some((-3, -3, -3, 125)) if hh % 2 == 0 else rng.randint(-4, 4)) for hh in range(self.heads)]
        self.gates += [gate(lambda: some((24, 30, 24, 0, -112))) for _ in range(self.heads * self.nh)]
        self.o_norm = [some((-1, 1)) * rng.randint(128, 255) / 128 for _ in range(self.heads * self.dv)]

    def ordinary_inputs(self):
        """Random numbers in the curves' bends. Head 0 is small enough for both norms' epsilons to matter."""
        rng, E = self.rng, len(self.entries)

        def bf16(size):
            return struct.unpack("<f", b"\0\0" + struct.pack("<f", rng.gauss(0, size))[2:])[0]

        def many(n, size):
            return [bf16(size) for _ in range(n)]

        self.fill_rings(lambda: oracle.f32(rng.gauss(0, 1)), lambda: 0.0)
        self.place_records(lambda: [oracle.f32(rng.gauss(0, 0.1)) for _ in range(self.dk)], lambda: oracle.f32(rng.gauss(0, 1)),
                           lambda: oracle.f32(rng.uniform(0.5, 1)))
        size = [1.0] * (self.ch + self.heads * self.dv)
        for _, at, n in self.channels(0):
            size[at:at + n] = [2.0 ** -12] * n
        for e in self.entries:
            for window in e["window"]:
                window[:] = [bf16(size[i // 3]) for i in range(self.ch * 3)]
        self.u = [[[bf16(s) for s in size] for _ in range(self.rows)] for _ in range(E)]
        for entry in self.u:
            for row in entry:
                row[self.ch:self.ch + self.dv] = many(self.dv, 0.01)
        self.x = [[many(self.d, 1) for _ in range(self.rows)] for _ in range(E)]
        self.conv = [many(4, 1) for _ in range(self.ch)]
        self.gates = [many(self.d, 0.2) for _ in range(self.heads * (1 + self.nh))]
        self.a_log, self.dt_bias = many(self.heads, 0.5), many(self.heads, 1)
        self.o_norm = many(self.heads * self.dv, 1)

    # ---- the format of launch.cpp

    def encode(self):
        args = dict(heads=self.heads, dk=self.dk, dv=self.dv, nh=self.nh, d=self.d, rows=self.rows * len(self.entries),
                    entry_rows=self.rows, factor=self.factor, offset=self.offset)
        args.update(self.args)
        flat = lambda table: sum((row for entry in table for row in entry), [])
        self.rech = ((self.nh + 4) & ~3) + self.nh * (self.dk + self.dv) + self.dk
        n = self.rows * len(self.entries) * self.heads
        buffers = [bf16s(flat(self.u)), bf16s(flat(self.x)), FILL16 * (n * self.dv), bf16s(sum(self.gates, [])),
                   bf16s(sum(self.conv, [])), bf16s(self.a_log + self.dt_bias), bf16s(self.o_norm), FILL32 * (n * self.rech)]
        parts = [struct.pack("<15I", *args.values(), self.room, self.seed, self.null, self.skewed, self.skew, len(self.entries))]
        parts += [struct.pack("<I", len(b)) + b for b in buffers]
        self.rings = []
        for e in self.entries:
            ring = b"".join(b"\x3C" * self.offset + f32s(S) + bf16s(w) + b"\x3C" * 12 for S, w in zip(e["S"], e["window"]))
            self.rings.append(ring)
            parts.append(struct.pack("<6I", e["position"], e["base"], e["commit"], e["ring"], self.stride, len(ring)) + ring)
        return b"".join(parts)

    # ---- what the published contract says is in memory afterwards

    def expected(self):
        """Per entry: None where the ring cannot hold the step, else its flags, out, reads and ring entries."""
        return [self.expected_entry(e, entry) for e, entry in enumerate(self.entries)]

    def expected_entry(self, e, entry):
        base, ring, position = entry["base"], entry["ring"], entry["position"]
        if self.factor and (self.rows >= ring or entry["commit"] + 2 > ring):
            return None
        chain = 0
        while self.factor and chain < entry["commit"] and (position - chain) % 64:
            chain += 1
        size, result = self.dv * self.dk, {"out": {}, "reads": {}, "S": {}, "window": {}, "record": {}}
        split = lambda flat, n: [list(flat[i:i + n]) for i in range(0, len(flat), n)]
        for hh in range(self.heads):
            S = split(entry["S"][(base - chain) % ring][hh * size:(hh + 1) * size], self.dk)
            for back in reversed(range(chain)):
                f = entry["S"][(base - back) % ring][hh * size:(hh + 1) * size]
                kh, vp = split(f[:self.nh * self.dk], self.dk), split(f[self.nh * self.dk:self.nh * (self.dk + self.dv)], self.dv)
                oracle.apply(self.op, S, f[self.nh * (self.dk + self.dv)], list(zip(kh, vp)))
            parts = self.channels(hh)
            window = {name: split(entry["window"][base][at * 3:(at + n) * 3], 3) for name, at, n in parts}
            conv = {name: self.conv[at:at + n] for name, at, n in parts}
            each = lambda table, letter: [table[letter, j] for j in range(self.nh)]
            for r in range(self.rows):
                raw = {name: self.u[e][r][at:at + n] for name, at, n in parts}
                gate = self.u[e][r][self.ch + hh * self.dv:self.ch + (hh + 1) * self.dv]
                first = self.heads + hh * self.nh
                out, y, (decay, updates) = oracle.head(
                    self.op, S, window, raw["q"], each(raw, "k"), each(raw, "v"), gate, conv["q"], each(conv, "k"),
                    each(conv, "v"), self.x[e][r], self.gates[hh], self.gates[first:first + self.nh], self.a_log[hh],
                    self.dt_bias[hh], self.o_norm[hh * self.dv:(hh + 1) * self.dv], MARGIN)
                to = (base + 1 + r) % ring
                result["out"][r, hh], result["reads"][hh, r] = out, y
                for name, at, n in parts:
                    result["window"][to, at] = bf16s(sum(window[name], []))
                if not self.factor or r == 0 or (position + r + 1) % 64 == 0:
                    result["S"][to, hh] = sum(S, [])
                else:
                    result["record"][to, hh] = sum((k for k, _ in updates), []) + sum((v for _, v in updates), []) + [decay]
        return result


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


def decode(reader, case):
    status, room, kept = reader.word(), reader.word(), reader.word()
    said = reader.bytes(reader.word()).decode()
    flags = [reader.word() for _ in case.entries]
    return dict(status=status, room=room, kept=kept, said=said, flags=flags, out=reader.bytes(reader.word()),
                records=reader.bytes(reader.word()), rings=[reader.bytes(reader.word()) for _ in case.entries])


def compare(case, expected, got, stats):
    """The first difference, or None. Every byte of out, records and the rings is accounted for."""
    if (got["status"], got["said"], got["room"]) != (0, "", 0):
        return f"status {got['status']} {got['said']!r}, room {got['room']}"
    if not got["kept"]:
        return "a guard or an input changed"
    exact, heads, rows, dv, rech = case.op is oracle.Exact, case.heads, case.rows, case.dv, case.rech
    voff = ((case.nh + 4) & ~3) + case.nh * case.dk

    def floats(seen, want, what):
        """Bits in the exact cases, else a distance. Returns the difference."""
        stats["values"] += len(want)
        if exact:
            return None if seen == f32s(want) else what
        largest = max(abs(w) for w in want)
        # The key puts a NaN first: max alone would drop one that is not the first value.
        off = max((abs(s - w) for s, w in zip(struct.unpack(f"<{len(want)}f", seen), want)), key=lambda t: (t != t, t)) / largest
        stats["off"] = max(stats["off"], off)
        return None if off <= BOUND else f"{what} is {off:.1e} off"

    for e, want in enumerate(expected):
        if got["flags"][e] != (NUMERIC_FAULT if want is None else 0):
            return f"entry {e}: flags {got['flags'][e]}"
        ring, before = bytearray(got["rings"][e]), case.rings[e]
        if want is None:  # what out holds is not specified
            if ring != before:
                return f"entry {e}: a ring that cannot hold the step was written"
            continue
        records = bytearray(got["records"][e * rows * heads * rech * 4:(e + 1) * rows * heads * rech * 4])

        def take(buffer, at, n, original):
            """What is at a place that may change; the original goes there, so that the rest compares as a whole."""
            seen = bytes(buffer[at:at + n])
            buffer[at:at + n] = original
            return seen

        checks = []
        for (to, hh), S in want["S"].items():
            at = to * case.stride + case.offset + hh * dv * case.dk * 4
            checks.append((take(ring, at, len(S) * 4, before[at:at + len(S) * 4]), S, f"entry {e} head {hh}: state in {to}"))
        for (to, hh), f in want["record"].items():
            at = to * case.stride + case.offset + hh * dv * case.dk * 4
            checks.append((take(ring, at, len(f) * 4, before[at:at + len(f) * 4]), f, f"entry {e} head {hh}: record in {to}"))
        for (to, c), w in want["window"].items():
            at = to * case.stride + case.offset + case.state + c * 6
            if take(ring, at, len(w), before[at:at + len(w)]) != w:
                return f"entry {e} channel {c}: window in {to}"
        for (hh, r), y in want["reads"].items():
            at = ((hh * rows + r) * rech + voff) * 4
            checks.append((take(records, at, dv * 4, FILL32 * dv), y, f"entry {e} head {hh} row {r}: gated read"))
        for seen, values, what in checks:
            wrong = floats(seen, values, what)
            if wrong:
                return wrong
        for (r, hh), out in want["out"].items():
            at = (((e * rows + r) * heads + hh) * dv) * 2
            stats["out"] += dv
            if got["out"][at:at + dv * 2] != struct.pack(f"<{dv}H", *out):
                return f"entry {e} head {hh} row {r}: out"
        if ring != before:
            return f"entry {e}: a write to the ring outside the step's entries"
        if bytes(records) != FILL32 * (len(records) // 4):
            return f"entry {e}: a write to the records outside the gated reads"
    return None


def cases():
    E, D = oracle.Exact, oracle.Double
    # name, arithmetic, seed, heads, dk, dv, nh, d, rows, entries (position, ring_base, commit_row, ring entries), factor
    return [
        Case("exact: two entries, rings that wrap", E, SEED["a"], 2, 16, 4, 2, 32, 2, [(5, 3, 0, 4), (90, 1, 0, 3)]),
        Case("exact: records written and replayed, grid at 64", E, SEED["b"], 2, 16, 4, 2, 32, 4, [(61, 1, 2, 6), (65, 4, 3, 6)], 1),
        Case("exact: eight segments, eight threads a row", E, SEED["c"], 1, 64, 2, 1, 496, 1, [(0, 0, 0, 2)]),
        Case("exact: rings too small for a step", E, SEED["d"], 1, 16, 2, 1, 32, 4, [(9, 1, 5, 6), (9, 1, 0, 4), (9, 1, 0, 6)], 1),
        Case("ordinary: one row, template 16x1", D, SEED["e"], 2, 128, 4, 2, 32, 1, [(7, 0, 0, 2)]),
        Case("ordinary: two rows, template 16x2", D, SEED["f"], 2, 128, 4, 2, 32, 2, [(7, 0, 0, 3)]),
        Case("ordinary: three rows, factors, template 16x3", D, SEED["g"], 2, 128, 4, 2, 32, 3, [(70, 1, 1, 5)], 1),
    ]


SEED = dict(a=3, b=1, c=1, d=1, e=1, f=1, g=1)


def refusals(case):
    """Calls K09 must turn down before it touches memory: the change, the status and the message."""
    odd = "K09: key dimension {}, value dimension {} or d_model {} is outside what the kernel handles".format
    unaligned = "K09: a buffer or the ring offset is not aligned for word loads"
    return {
        "no rows": (dict(rows=0, entry_rows=0), INVALID, "K09: empty geometry"),
        "no heads": (dict(heads=0), INVALID, "K09: empty geometry"),
        "part of an entry": (dict(rows=5), INVALID, "K09: 5 rows are not whole entries of 4"),
        "no input": (dict(null=U), INVALID, "K09: null buffer"),
        "no records": (dict(null=RECORDS), INVALID,
                       "K09: the CUDA mixer needs the records scratch (heads × rows × record floats)"),
        "a key dimension of 12": (dict(dk=12), UNSUPPORTED, odd(12, 2, 32)),
        "three threads a row": (dict(dk=24), UNSUPPORTED, odd(24, 2, 32)),
        "an odd value dimension": (dict(dv=3), UNSUPPORTED, odd(16, 3, 32)),
        "an odd d_model": (dict(d=31), UNSUPPORTED, odd(16, 2, 31)),
        "more than 1024 threads": (dict(dv=514), UNSUPPORTED, odd(16, 514, 32)),
        "nine rows": (dict(rows=9, entry_rows=9), UNSUPPORTED, "K09: 9 rows per entry; a window has at most 8"),
        "u off a word": (dict(skewed=U, skew=2), UNSUPPORTED, unaligned),
        "conv off a double word": (dict(skewed=CONV, skew=4), UNSUPPORTED, unaligned),
        "a ring offset off a word": (dict(offset=18), UNSUPPORTED, unaligned),
        "a record larger than a state": (dict(nh=2), UNSUPPORTED,
                                         "K09: a factor record (37 floats) does not fit a head's state (32 floats)"),
        "more shared memory than a block has": (dict(d=65536), UNSUPPORTED, None),
    }


K, G, C = "kernels/k09_decode.cu", "kernels/k09_gdp.cuh", "kernels/common.cuh"
LOAD = "load8(S, (const float*)(g.entry(base + g.entries - chain) + soff), tpr);"
WAIT = "  cp_commit();\n  cp_wait<0>();\n"
BARRIER = """  /* Every load from the ring precedes the first store to it: the destinations may be sources.
   * Other blocks own other heads' shares and channels, or other rings. */
  __syncthreads();
"""
# One wrong thing in a copy of the kernel each: its text and the replacement.
FAULTS = {
    "the norm before the output gate": [
        (K, "= __fmul_rn(o, siluf(bf16_to_f32(uu[r * urow + hch + arow])));", "= o;"),
        (K, "o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rn), bf16_to_f32(on[a])));",
            "o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rn), bf16_to_f32(on[a])) * siluf(bf16_to_f32(uu[t * urow + hch + a])));"),
        (K, "rr[a] = y[a];", "rr[a] = __fmul_rn(y[a], siluf(bf16_to_f32(uu[t * urow + hch + a])));")],
    "no decay": [(K, "S[i] = __fmul_rn(S[i], e);", ";")],
    "the decay's two parameters swapped": [(K, "decay_gate(tot, a_log, dt_bias)", "decay_gate(tot, dt_bias, a_log)")],
    "a decay without softplus": [(G, "log1pf(expf(t))", "t")],
    "a gate's last segment left out": [(K, "s < kPrepWarps; s++) tot", "s < kPrepWarps - 1u; s++) tot")],
    "ReLU for SiLU": [(C, "return x * sigmoidf(x);", "return fmaxf(x, 0.0f);")],
    "the convolution backwards": [(K, "conv4(t0, t1, t2, t3, cw)", "conv4(t3, t2, t1, t0, cw)")],
    "the window stored newest first": [(K, "w[0] = (uint16_t)(__float_as_uint(t1) >> 16);", "w[0] = (uint16_t)(__float_as_uint(t3) >> 16);"),
                                       (K, "w[2] = (uint16_t)(__float_as_uint(t3) >> 16);", "w[2] = (uint16_t)(__float_as_uint(t1) >> 16);")],
    "every update with the first beta": [(K, "sk), rec[1u + j]);", "sk), rec[1u]);")],
    "the state's part added, not subtracted": [(K, "__fsub_rn(rec[p.voff", "__fadd_rn(rec[p.voff")],
    "the read without 1/sqrt(dk)": [(K, "p.qscale = 1.0f / sqrtf((float)p.dk);", "p.qscale = 1.0f;")],
    "no epsilon in the L2 norm": [(K, "sqrtf(__fadd_rn(ss, 1e-6f))", "sqrtf(ss)")],
    "no epsilon in the RMS norm": [(K, "__fadd_rn(ss / (float)p.dv, 1e-5f)", "(ss / (float)p.dv)")],
    "a sum for the mean in the RMS norm": [(K, "ss / (float)p.dv", "ss")],
    "head 0's output norm for all": [(K, "p.o_norm + hh * p.dv", "p.o_norm")],
    "entry 0's control block for all": [(K, "row_at(p.ctl, p.ctl_stride, blockIdx.y)", "row_at(p.ctl, p.ctl_stride, 0u)")],
    "the state one entry late": [(K, "store8((float*)(g.entry(base + 1u + r)", "store8((float*)(g.entry(base + 2u + r)")],
    "no full state at the grid": [(K, " || ((position + r + 1u) & 63u) == 0u", "")],
    "a chain past the grid": [(K, " && ((position - chain) & 63u) != 0u", "")],
    "records ignored at the start": [(K, LOAD, LOAD.replace("- chain", ""))],
    "a replay without its decay": [(G, "S[i] = __fmul_rn(S[i], e);", ";")],
    "a record without its decay": [(K, "vps[r * vc + (i - kc)] : rec[0];", "vps[r * vc + (i - kc)] : 1.0f;")],
    "a step stored in a ring too small": [(K, "store = rows < g.entries && commit + 2u <= g.entries && commit <= kMaxChain;",
                                              "store = true; if (!(rows < g.entries && commit + 2u <= g.entries) && hh == 0u && tid == 0u) atomicOr(&ctl->flags_out, 4u);")],
    "a ring too small and no flag": [(K, "(uint32_t)SPK_CTL_NUMERIC_FAULT", "0u")],
    "the wait for the copies behind the barrier": [(K, WAIT + BARRIER, "  __syncthreads();\n" + WAIT)],
}

TRAP, ALL = "an instruction the emulator does not have", (1, 2, 3, 4, 5, 6, 7)
LDG = "an __ldg of what is no weight: a kernel may have written it, and takes a plain load"
A_LOG, RINV = "const float a_log = bf16_to_f32(p.decay_params[hh])", "rinv[r * roles + w] = 1.0f / sqrtf(__fadd_rn(ss, 1e-6f));"
RECORD = "stage(sm, p.at.fac + t * p.factor_bytes, record(t), p.factor_bytes);"
PARTS = "for (uint32_t t0 = 0; t0 < chain; t0 += p.fac_n) {"
# PTX and loads that must stop the emulator, never give a number: the edit, the message and the cases that stop.
# K09 itself uses none of these.
STOPS = {
    "rcp.approx": ([(K, RINV, "rinv[r * roles + w] = rcp_in_range(sqrtf(__fadd_rn(ss, 1e-6f)));")], TRAP, ALL),
    "rsqrt.approx": ([(K, RINV, "rinv[r * roles + w] = 1.0f / sqrt_in_range(__fadd_rn(ss, 1e-6f));")], TRAP, ALL),
    "ex2.approx": ([(K, RINV, RINV + " (void)clamp_tanh(ss, ClampP{});")], TRAP, ALL),
    "cvt.rn.bf16x2, unwrapped": ([(K, "o[a] = f32_to_bf16(__fmul_rn(__fmul_rn(y[a], rn), bf16_to_f32(on[a])));",
                                      "o[a] = (uint16_t)pack_bf16_finite(__fmul_rn(__fmul_rn(y[a], rn), bf16_to_f32(on[a])), 0.0f);")], TRAP, ALL),
    "ld.global with an L2 hint": ([(K, A_LOG, "(void)spk_ld_block4((const uint32_t*)p.conv); " + A_LOG)], TRAP, ALL),
    "createpolicy": ([(K, A_LOG, "(void)spk_l2_policy_evict_first(); " + A_LOG)], TRAP, ALL),
    "__ldg outside registered weights": ([(K, A_LOG, "(void)__ldg((const uint32_t*)p.conv); " + A_LOG)], LDG, ALL),
    "a 16-byte cp.async from an odd source": ([(K, "(((uint32_t)(uintptr_t)src | off | bytes) & 15u)", "((off | bytes) & 15u)")],
                                              "cp.async: the source is not aligned", (1, 2, 4, 7)),
    "a cp.async nobody waits for": ([(K, WAIT + BARRIER, "  cp_commit();\n" + BARRIER)],
                                    "a thread ends with a cp.async it never waited for", ALL),
    "a cp.async waited for before its commit": ([(K, WAIT + BARRIER, "  cp_wait<0>();\n  cp_commit();\n" + BARRIER)],
                                                "a thread ends with a cp.async it never waited for", ALL),
}
# Which of K09's own paths the cases run: a trap on the path stops exactly these.
PATHS = {
    "cp.async.cg, 16 bytes": ([(K, "cp_async16(sm + off + o, s + o);", "cp_async16z(sm + off + o, s + o, 16u);")], TRAP, ALL),
    "cp.async.ca, 4 bytes": ([(K, "cp_async4(sm + off + o, s + o);", "cp_async4z(sm + off + o, s + o, 4u);")], TRAP, ALL),
    "records staged at once": ([(K, RECORD, "{ emu::no_instruction(); " + RECORD + " }")], TRAP, (2, 7)),
    "atomicOr on the control block": ([(K, "atomicOr(&ctl->flags_out", "emu::no_instruction(), atomicOr(&ctl->flags_out")], TRAP, (4,)),
    "records staged in parts, over x": ([(K, PARTS, PARTS + " emu::no_instruction();")], TRAP, ()),
    "segments and vectors over gate_w and x": ([(K, "    if (p.reuse) {\n", "    if (p.reuse) {\n      emu::no_instruction();\n")], TRAP, ()),
}
# Accepted and without effect here: griddepcontrol, the L2 prefetch, __launch_bounds__ and the shared memory attribute. Wrong ones go unseen.
UNSEEN = [(K, "  spk_pdl_entry();\n", "  spk_prefetch_l2(nullptr, 128u, 0u, 1u);\n"), (K, "__launch_bounds__(kScanThreads)", "__launch_bounds__(1)"),
          (K, "(int)kSmemLimit)", "0)")]

# The exact cases sit where these curves are flat, so an ordinary one has to find a fault in them.
CURVES = {"a decay without softplus", "ReLU for SiLU", "no epsilon in the L2 norm", "no epsilon in the RMS norm"}
ORDINARY = 5, 6, 7


def compile_in(crate, source, program, objects):
    includes = [f"-I{p}" for p in (ADAPTER, crate / "kernels", crate / "include", ROOT / "emu/include", ROOT / "emu")]
    return subprocess.run([str(a) for a in ("g++", *FLAGS, *includes, source, *objects, "-o", program)],
                          capture_output=True, text=True, timeout=600, env={**os.environ, "LC_ALL": "C"})


def missing(result):
    """The primitives a failed build lacks, or nothing if it failed for any other reason too."""
    names = set()
    for line in result.stderr.splitlines():
        if re.search(r"\berror:|undefined reference", line):
            found = [n for n in NEEDS if re.search(rf"'{n}' was not declared|there are no arguments to '{n}'", line)
                     or f"{NEEDS[n].split('/')[-1]}: No such file" in line]
            if not found:
                return []
            names.update(found)
    return sorted(names)


def play(program, batch):
    """Runs cases in one process: their results, or what went wrong."""
    result = subprocess.run([str(program)], input=struct.pack("<I", len(batch)) + b"".join(c.encode() for c in batch),
                            capture_output=True, timeout=300)
    if result.returncode or result.stderr:
        return None, f"exit {result.returncode} {result.stderr.decode(errors='replace').strip()[:200]}"
    reader = Reader(result.stdout)
    got = [decode(reader, c) for c in batch]
    if reader.at != len(result.stdout):
        return None, "output left over"
    return got, None


def materialize(repo, crate):
    listed = {p.split("sparkplug-cuda/")[1]: h for h, p in (l.split() for l in (ADAPTER / "source.sha256").read_text().splitlines())}
    for path, (blob, digest) in PINS.items():
        result = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", blob], capture_output=True, timeout=30)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != (digest or listed[path]):
            sys.exit(f"FAIL {path}: the repository does not have the pinned blob {blob}")
        (crate / path).parent.mkdir(parents=True, exist_ok=True)
        (crate / path).write_bytes(result.stdout)
    print(f"ok {len(PINS)} pinned files, unchanged")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k09-gdp-") as temp:
        out = Path(temp)
        crate = out / "good/crates/sparkplug-cuda"
        materialize(sys.argv[1], crate)
        # The rest of the core and the adapter's runtime do not see K09: their objects serve every copy.
        objects = []
        for source in (ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp", ADAPTER / "runtime.cpp"):
            objects.append(out / f"{source.stem}.o")
            built = compile_in(crate, source, objects[-1], ["-c"])
            need(built.returncode == 0, f"{source.name} builds", built.stderr)
        built = compile_in(crate, HERE / "launch.cpp", out / "k09", objects)
        if built.returncode and missing(built):
            print("UNRESOLVED DEPENDENCY: this core has no " + " and no ".join(f"{n} ({NEEDS[n]})" for n in missing(built))
                  + ". No K09 case ran.")
            sys.exit(4)
        need(built.returncode == 0, "the unchanged K09 builds and links", built.stderr)

        table = cases()
        expected = [c.expected() for c in table]
        for number, (case, want) in enumerate(zip(table, expected), 1):
            stats = dict(values=0, out=0, off=0.0)
            for room in ROOMS:
                for seed in SEEDS:
                    case.room, case.seed = room, seed
                    got, wrong = play(out / "k09", [case])
                    wrong = wrong or compare(case, want, got[0], stats)
                    if wrong:
                        sys.exit(f"FAIL {case.name}, room {room}, seed {seed}: {wrong}")
            runs = len(ROOMS) * len(SEEDS)
            print(f"ok case {number}, {case.name}: {stats['out'] // runs} outputs and "
                  + (f"{stats['values'] // runs} FP32 values to the bit" if case.op is oracle.Exact else
                     f"{stats['values'] // runs} FP32 values at most {stats['off']:.1e} off"), flush=True)

        small = table[3]
        for name, (change, status, message) in refusals(small).items():
            case = copy.copy(small)
            case.args = {k: v for k, v in change.items() if k not in ("null", "skewed", "skew")}
            for key in ("null", "skewed", "skew"):
                setattr(case, key, change.get(key, getattr(small, key)))
            got, wrong = play(out / "k09", [case])
            if wrong:
                sys.exit(f"FAIL the refusal of {name}: {wrong}")
            got = got[0]
            n = case.rows * len(case.entries) * case.heads
            untouched = (got["out"], got["records"], got["rings"], got["flags"], got["kept"], got["room"]) == (
                FILL16 * (n * case.dv), FILL32 * (n * case.rech), case.rings, [0] * len(case.entries), 1, case.room)
            fits = got["said"] == message if message else "do not fit the shared memory of a block" in got["said"]
            need(got["status"] == status and fits and untouched, f"refused, nothing written: {name}", str(got)[:400])

        def changed(name, edits):
            """A copy of the kernel with these edits, built. Returns the program, or what went wrong."""
            copy_of = out / name / "crates/sparkplug-cuda"
            for path in PINS:
                (copy_of / path).parent.mkdir(parents=True, exist_ok=True)
                (copy_of / path).write_bytes((crate / path).read_bytes())
            for path, old, new in edits:
                text = (copy_of / path).read_text()
                if text.count(old) != 1:
                    return None, f"FAIL {path} has {text.count(old)} places for: {old}"
                (copy_of / path).write_text(text.replace(old, new))
            built = compile_in(copy_of, HERE / "launch.cpp", out / name / "k09", objects)
            return out / name / "k09", f"FAIL the copy does not build: {built.stderr}" if built.returncode else None

        # The workers share the input data. Give each play its own Case since
        # encode() replaces rech and rings, which compare() needs after play.
        def broken(item):
            i, (name, edits) = item
            program, wrong = changed(f"fault{i}", edits)
            if wrong:
                return name, wrong
            found = []
            for number, (template, want) in enumerate(zip(table, expected), 1):
                case = copy.copy(template)
                got, wrong = play(program, [case])
                if wrong:
                    return name, f"FAIL {case.name}: it stopped, which is not the difference looked for: {wrong}"
                wrong = compare(case, want, got[0], dict(values=0, out=0, off=0.0))
                if wrong:
                    found.append((number, wrong))
            by = ORDINARY if name in CURVES else range(1, len(table) + 1)
            if not any(number in by for number, _ in found):
                return name, f"FAIL not found: {found}"
            return name, f"cases {' '.join(str(number) for number, _ in found)}; {found[0][1]}"

        def stopped(item):
            """The cases that a copy stops, all with one message. The others must pass."""
            i, (name, (edits, message, cases_that_stop)) = item
            program, wrong = changed(f"stop{i}", edits)
            if wrong:
                return name, wrong
            stops = []
            for number, (template, want) in enumerate(zip(table, expected), 1):
                case = copy.copy(template)
                got, wrong = play(program, [case])
                if wrong and wrong.startswith(f"exit {-signal.SIGABRT} cuda_emu: {message} (block "):
                    stops.append(number)
                    continue
                wrong = wrong or compare(case, want, got[0], dict(values=0, out=0, off=0.0))
                if wrong:
                    return name, f"FAIL {case.name}: {wrong}"
            if tuple(stops) != cases_that_stop:
                return name, f"FAIL stops cases {stops}, not {cases_that_stop}"
            return name, "cases " + " ".join(map(str, stops)) if stops else "no case"

        for case in table:
            case.room, case.seed = 2, 1
        with ThreadPoolExecutor(4) as pool:
            for name, found in pool.map(broken, enumerate(FAULTS.items())):
                need(not found.startswith("FAIL"), f"found: {name} ({found})")
            for name, found in pool.map(stopped, enumerate({**STOPS, **PATHS}.items())):
                need(not found.startswith("FAIL"), (f"run by {found}: {name}" if name in PATHS else f"stops, {found}: {name}"), found)
            name, found = stopped((len(STOPS) + len(PATHS), ("unseen", (UNSEEN, TRAP, ()))))
            need(found == "no case", "not modelled, and a wrong one goes unseen: the wait for the grid before, an L2 prefetch, "
                                     "the launch bound, the shared memory attribute", found)

        # Without either primitive this wrapper must say so, and nothing else may pass for that.
        source = (HERE / "launch.cpp").read_text()
        for name, line in {"atomicOr": "#define SPARKPLUG_EMU_ATOMIC_OR_U32\n", "cudaLaunchKernelEx": '#include "launch_ex.h"\n'}.items():
            if source.count(line) != 1:
                sys.exit(f"FAIL launch.cpp has not one place for {name}")
            (out / "without.cpp").write_text(source.replace(line, ""))
            result = compile_in(crate, out / "without.cpp", out / "without", objects)
            need(result.returncode and missing(result) == [name], f"does not build without {name}, and for no other reason", result.stderr)
        (out / "without.cpp").write_text(source.replace("#define SPARKPLUG_EMU_ATOMIC_OR_U32\n", "") + "int other = unknown;\n")
        result = compile_in(crate, out / "without.cpp", out / "without", objects)
        need(result.returncode and not missing(result), "another build error is not taken for a missing primitive", result.stderr)
    print("K09: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    main()

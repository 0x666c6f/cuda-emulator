# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged K12 (smqa_attend) on the CPU against an independent scalar oracle.

    python3 tests/k12_smqa/check.py SPARKPLUG_GIT_REPOSITORY

Exit 0: all cases match, all refusals refuse, all faults are found, and PTX and load
paths behave as listed. Exit 4: the core lacks a primitive K12 needs, and no
case ran. Exit 1: anything else."""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import re
import shutil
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
PINS = {  # blobs; the SHA-256 of each is in adapters/sparkplug/source.sha256
    "kernels/common.cuh": "2c79fd93b7a66a3aaa7be7acba1f725ba1280df0",
    "kernels/spk_l2hint.cuh": "6953fb429aea760860ea70a050d0a502f9552d68",
    "include/sparkplug_cuda.h": "53dc3b5d568a7fd207349b98ce138fe1fef57589",
    "shim/rt_internal.h": "d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0",
    "kernels/k11_dsa.cu": "492e6ee1d4529df0efbade58bac68ad6f1c8ca76",
}
NEEDS = "tensor_inputs.h", "mma_exact.h", "fsub_rn.h"  # headers of emu/ without which nothing here can run
UNSUPPORTED, INVALID = 2, 4
QKV, SEL, OUT, PARTS, CTL, SLOT = range(6)
NONE = 99
UNMAPPED = 0xFFFFFFFF
FILL16, FILL32 = b"\x77\x77", struct.pack("<f", -7.0)
SEEDS = 1, 2, 3
SMS = 20                # of the wrapper's runtime
MILLION = 1 << 20
# How far a result may be off, of the sum of the sizes of what is added. On the tensor core a weight is two BF16 halves, which
# leaves it up to 2^-17 off.
TENSOR, SCALAR = 1e-5, 2e-6


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}")
    print("ok", what, flush=True)


def width(hd):
    return 2 * hd + 8 * ((hd + 127) // 128)


def pad32(n):
    return (n + 31) // 32 * 32


def row_floats(heads, hd, blocks):
    """The floats of `parts` that a row split over so many blocks takes (sparkplug_cuda.h)."""
    return pad32(2 * heads * blocks) + blocks * heads * pad32(hd)


class Slot:
    """KV rows of one layer. Pages maps logical to physical ones; without it a position is its row."""

    def __init__(self, rng, hd, capacity, pages=None, skew=0):
        self.rng, self.hd, self.capacity, self.pages, self.skew = rng, hd, capacity, pages, skew
        self.table = None
        if pages is not None:
            self.table = [UNMAPPED] * ((capacity + 255) // 256)
            for logical, physical in pages.items():
                self.table[logical] = physical
        self.rows = {}  # record: (bytes, keys, values)

    def position(self):
        """A position with a KV row."""
        if self.pages is None:
            return self.rng.randrange(self.capacity)
        return self.rng.choice(sorted(self.pages)) * 256 + self.rng.randrange(256)

    def row(self, position):
        at = oracle.record(position, self.capacity, self.table)
        if at is None:
            return None
        if at not in self.rows:
            rng, groups = self.rng, (self.hd + 127) // 128
            codes = bytes(c & 0xF3 if c & 127 == 127 else c for c in rng.randbytes(2 * self.hd))
            row = codes + struct.pack(f"<{2 * groups}f", *(2.0 ** rng.randint(-8, -4) for _ in range(2 * groups)))
            self.rows[at] = row, *oracle.row_values(row, self.hd)
        return self.rows[at][1:]

    def encode(self):
        table = struct.pack(f"<{len(self.table)}I", *self.table) if self.table else b""
        size = max(self.capacity, max(self.pages.values()) * 256 + 256 if self.pages else 0)
        return (struct.pack("<QI", self.capacity, len(table)) + table
                + struct.pack("<QII", size * width(self.hd), self.skew, len(self.rows))
                + b"".join(struct.pack("<I", at) + row[0] for at, row in self.rows.items()))


class Case:
    """Rows of queries and selections. `kinds` names what each row selects."""

    def __init__(self, name, seed, heads, hd, topk, kinds, slots, layer, per=0, commit=None, room=0):
        self.name, self.heads, self.hd, self.topk, self.layer, self.per, self.commit = name, heads, hd, topk, layer, per, commit
        self.rng = rng = random.Random(seed)
        self.slots = [Slot(rng, hd, *s) for s in slots]
        self.rows = len(kinds)
        self.room = room  # the floats of `parts`; 0 for none
        self.q = [[oracle.bf16(rng.uniform(-1, 1)) for _ in range((heads + 2) * hd)] for _ in kinds]
        self.sel = [self.select(kind, self.slot_of(r)) for r, kind in enumerate(kinds)]
        for r in range(self.rows):
            for s in self.sel[r]:
                self.slot_of(r).row(s)
        self.seed, self.null, self.skewed, self.skew, self.args, self.k11 = 1, NONE, NONE, 0, {}, 0

    def slot_of(self, r):
        return self.slots[r // self.per if self.per else 0]

    def select(self, kind, slot):
        rng, n = self.rng, self.topk
        any_ = [slot.position() for _ in range(n)]
        unmapped = [p * 256 + 7 for p, e in enumerate(slot.table or []) if e == UNMAPPED]
        past = [slot.capacity, slot.capacity + 3, 2 ** 31 - 1]
        if kind == "all":
            return any_
        if kind == "ends":  # in order, with the first and the last position
            return sorted([0, slot.capacity - 1] + any_[2:])
        if kind == "holes":
            return [s if i % 3 != 1 else rng.choice([-1, -2 ** 31] + past + unmapped) for i, s in enumerate(any_)]
        if kind == "last":  # one position in the last entry
            return [-1] * (n - 1) + any_[:1]
        if kind == "late":  # nothing in the first chunk
            return [rng.choice(unmapped or [-1]) for _ in range(min(32, n - 1))] + any_[min(32, n - 1):]
        if kind == "none":
            return [rng.choice([-1] + past + unmapped) for _ in range(n)]
        raise KeyError(kind)

    # ---- how the launcher has to split it: as many blocks as fill the device and as `parts` holds

    def split(self):
        chunks = (self.topk + 31) // 32
        own = self.per or (1 if self.commit is not None else self.rows)
        wide = 2 * SMS // (1 if own <= 8 else own)
        blocks = min(wide, chunks) if self.room else 1
        while blocks > 1 and own * row_floats(self.heads, self.hd, blocks) > self.room:
            blocks -= 1
        blocks = max(blocks, 1)
        each = (chunks + blocks - 1) // blocks
        return (chunks + each - 1) // each, each

    def launches(self):
        blocks, _ = self.split()
        rows = 1 if self.commit is not None else self.rows
        first = [(0 if self.hd % 32 == 0 else 1, rows, blocks)]
        return first + [(2, rows, self.heads)] if blocks > 1 else first

    def alone(self, r):
        """Row r as a call of its own, with room for the same split."""
        one = object.__new__(Case)
        one.__dict__.update(self.__dict__)
        one.q, one.sel, one.rows, one.slots, one.per, one.commit = [self.q[r]], [self.sel[r]], 1, [self.slot_of(r)], 0, None
        one.room = row_floats(self.heads, self.hd, self.split()[0]) if self.room else 0
        return one

    # ---- the format of launch.cpp

    def encode(self):
        args = dict(rows=self.rows, layer=self.layer, heads=self.heads, hd=self.hd, topk=self.topk,
                    row_sel=0 if self.commit is None else 1, room=self.room, per=self.per)
        args.update(self.args)
        q = b"".join(struct.pack("<f", x)[2:] for row in self.q for x in row)
        sel = struct.pack(f"<{self.rows * self.topk}i", *sum(self.sel, []))
        head = struct.pack("<17I", self.k11, *args.values(), self.commit or 0, self.seed, self.null, self.skewed, self.skew,
                           self.layer, width(self.hd), len(self.slots))
        buffers = q, sel, FILL16 * (self.rows * self.heads * self.hd), FILL32 * self.room
        return head + b"".join(struct.pack("<I", len(b)) + b for b in buffers) + b"".join(s.encode() for s in self.slots)

    # ---- what has to be in memory afterwards

    def expected(self):
        blocks, each = self.split()
        spans = [range(b * each * 32, min((b + 1) * each * 32, self.topk)) for b in range(blocks)]
        result = {}
        for r in range(self.rows) if self.commit is None else [self.commit]:
            q = [self.q[r][h * self.hd:(h + 1) * self.hd] for h in range(self.heads)]
            result[r] = oracle.attend(q, [self.slot_of(r).row(s) for s in self.sel[r]], spans, self.hd)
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


def decode(reader):
    status, kept = reader.word(), reader.word()
    said = reader.bytes(reader.word()).decode()
    launches = [(reader.word(), reader.word(), reader.word()) for _ in range(reader.word())]
    return dict(status=status, kept=kept, said=said, launches=launches, out=reader.bytes(reader.word()),
                parts=reader.bytes(reader.word()))


def compare(case, expected, got, stats):
    """The first difference, or None. Every byte of out and parts is accounted for."""
    if (got["status"], got["said"]) != (0, ""):
        return f"status {got['status']} {got['said']!r}"
    if got["launches"] != case.launches():
        return f"launches {got['launches']}, not {case.launches()}"
    if not got["kept"]:
        return "a guard or an input changed"
    H, hd, pad, bound = case.heads, case.hd, pad32(case.hd), SCALAR if case.hd % 32 else TENSOR
    out, parts = bytearray(got["out"]), bytearray(got["parts"])

    def off(seen, want, size, what):
        """The distance from what is wanted, of `size`. NaN is as far as it gets."""
        stats["values"] += 1
        d = 0.0 if seen == want else abs(seen - want) / size if size and math.isfinite(seen) else math.inf
        stats["off"] = max(stats["off"], d)
        return None if d <= bound else f"{what} is {seen:.6g}, not {want:.6g}"

    for index, (r, heads) in enumerate(expected.items()):
        base = index * row_floats(H, hd, case.split()[0])
        for h, (whole, blocks) in enumerate(heads):
            at = (r * H + h) * hd * 2
            seen = struct.unpack(f"<{hd}H", out[at:at + 2 * hd])
            out[at:at + 2 * hd] = FILL16 * hd
            for c, bits in enumerate(seen):
                mean = whole.parts[c] / whole.sum if whole.sum else 0.0
                slack = bound * whole.sizes[c] / whole.sum if whole.sum else 0.0
                low, high, value = oracle.bf16(mean - slack), oracle.bf16(mean + slack), oracle.bf16_value(bits)
                stats["out"] += 1
                stats["ties"] += low != high
                if not low <= value <= high:
                    return f"row {r} head {h} channel {c}: out is {value:.6g}, not {oracle.bf16(mean):.6g}"
            for b, sums in enumerate(blocks):
                place = (base + (h * len(blocks) + b) * 2) * 4
                largest, total = struct.unpack("<2f", parts[place:place + 8])
                parts[place:place + 8] = FILL32 * 2
                where = f"row {r} head {h} block {b}"
                wrong = (off(largest, sums.largest, max(1.0, abs(sums.largest)), f"{where}: the largest score")
                         or off(total, sums.sum, sums.sum, f"{where}: the sum of the weights"))
                place = (base + pad32(2 * H * len(blocks)) + (b * H + h) * pad) * 4
                partial = struct.unpack(f"<{hd}f", parts[place:place + 4 * hd])
                parts[place:place + 4 * hd] = FILL32 * hd
                for c in range(hd):
                    wrong = wrong or off(partial[c], sums.parts[c], sums.sizes[c], f"{where} channel {c}: the partial sum")
                if wrong:
                    return wrong
    if bytes(out) != FILL16 * (len(out) // 2):
        return "a write to out outside the rows of the call"
    if bytes(parts) != FILL32 * (len(parts) // 4):
        return "a write to parts outside the sums"
    return None


def cases():
    far = {0: 32100, 1: 3, 2047: 32101, 4000: 0, 4095: 2}  # row 32100 * 256 of 528 bytes begins past 4 GiB
    rf = row_floats
    # name, seed, heads, hd, topk, what each row selects, slots (capacity, pages, skew), layer
    return [
        Case("tensor core: 2,048 of 1,048,576 positions, 32 blocks", 1, 16, 256, 2048, ["ends"], [(MILLION,)], 0, room=rf(16, 256, 40)),
        Case("tensor core: a window over pages, rows past 4 GiB", 2, 16, 256, 96, ["all", "holes", "late", "none"],
             [(MILLION, far, 4)], 15),
        Case("tensor core: two entries, one paged", 3, 5, 160, 70, ["holes", "all", "last", "all"],
             [(MILLION, {4095: 1, 9: 6}, 4), (3000, None, 100)], 3, per=2, room=4 * rf(5, 160, 3)),
        Case("tensor core: the commit row", 4, 9, 32, 33, ["all", "all", "holes"], [(700, {0: 2, 1: 0})], 1, commit=2),
        Case("tensor core: nine rows, four blocks each", 5, 2, 128, 200, ["all", "holes", "late"] * 3, [(MILLION,)], 2,
             room=9 * rf(2, 128, 7)),
        Case("scalar: two blocks a row", 6, 5, 20, 70, ["holes", "last"], [(200, None, 4)], 0, room=2 * rf(5, 20, 2)),
        Case("scalar: a window over pages, rows past 4 GiB", 7, 16, 200, 100, ["all", "holes", "late", "none"],
             [(MILLION, {**far, 0: 42000}, 12)], 7),
    ]




def compile_in(crate, source, program, objects, core=ROOT / "emu"):
    includes = [f"-I{p}" for p in (ADAPTER, crate / "kernels", crate / "include", core / "include", core)]
    return subprocess.run([str(a) for a in ("g++", *FLAGS, *includes, source, *objects, "-o", program)],
                          capture_output=True, text=True, timeout=600, env={**os.environ, "LC_ALL": "C"})


def play(program, batch):
    """Runs cases in one process: their results, or what went wrong."""
    result = subprocess.run([str(program)], input=struct.pack("<I", len(batch)) + b"".join(c.encode() for c in batch),
                            capture_output=True, timeout=300)
    if result.returncode or result.stderr:
        return None, f"exit {result.returncode} {result.stderr.decode(errors='replace').strip()[:200]}"
    reader = Reader(result.stdout)
    got = [decode(reader) for _ in batch]
    if reader.at != len(result.stdout):
        return None, "output left over"
    return got, None


def refusals(case):
    """Calls K12 must turn down before it touches memory: the change, the status and the message."""
    odd = ("K12: {} heads of {} are outside what the kernel handles (at most 16 heads of at most 256, a multiple of 4)").format
    empty = "K12: empty geometry or null buffer"
    unaligned = "K12: qkv and parts must be 8-byte aligned, out 4-byte aligned"
    return {
        "no slot": (dict(null=SLOT), INVALID, "K12: SMQA needs the active-slot record"),
        "no rows": (dict(rows=0), INVALID, empty),
        "no heads": (dict(heads=0), INVALID, empty),
        "nothing to select": (dict(topk=0), INVALID, empty),
        "no input": (dict(null=QKV), INVALID, empty),
        "no selection": (dict(null=SEL), INVALID, empty),
        "no output": (dict(null=OUT), INVALID, empty),
        "a KV layer a slot does not have": (dict(layer=16), INVALID, "K12: KV layer 16; a slot has 16"),
        "a commit row and no control block": (dict(row_sel=1, per=0, null=CTL), INVALID, "K12: null ctl"),
        "part of an entry": (dict(per=3), INVALID, "K12: 4 rows are not whole entries of 3"),
        "entries and a commit row": (dict(row_sel=1), INVALID, "K12: 4 rows are not whole entries of 2"),
        "a head dimension of 30": (dict(hd=30), UNSUPPORTED, odd(5, 30)),
        "a head dimension of 260": (dict(hd=260), UNSUPPORTED, odd(5, 260)),
        "17 heads": (dict(heads=17), UNSUPPORTED, odd(17, 160)),
        "qkv off a double word": (dict(skewed=QKV, skew=4), INVALID, unaligned),
        "parts off a double word": (dict(skewed=PARTS, skew=4), INVALID, unaligned),
        "out off a word": (dict(skewed=OUT, skew=2), INVALID, unaligned),
        "parts for one entry of two": (dict(room=2 * row_floats(5, 160, 3)), INVALID,
                                       f"K12: parts holds {2 * row_floats(5, 160, 3)} floats, too few for the batch's 4 rows"),
    }


K, C = "kernels/k11_dsa.cu", "kernels/common.cuh"
ALL, TC, LINES = (1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 4, 5), "by the line: "
COPIED = "    __syncthreads();\n\n    /* Scores of positions"
# One wrong thing in a copy of the kernel each: the text, how often it is there, and the replacement; and the cases that find it.
# LINES: in the build that loads the KV rows by whole lines.
FAULTS = {
    "positions taken for rows, page table or not": ([(K, "at = spk_kv_row(sv, (uint64_t)s)", 1, "at = (uint64_t)s")], (2, 3, 4, 7)),
    "a page's low position bits dropped": ([(C, "| (pos & ((1u << SPK_KV_PAGE_SHIFT) - 1u))", 1, "")], (2, 3, 4, 7)),
    "a page number of 8 bits": ([(C, "t[pos >> SPK_KV_PAGE_SHIFT]", 1, "t[(pos >> SPK_KV_PAGE_SHIFT) & 255u]")], (2, 3, 7)),
    "a page number of 15 bits": (
        [(C, "(uint64_t)t[pos >> SPK_KV_PAGE_SHIFT]", 1, "(uint64_t)(t[pos >> SPK_KV_PAGE_SHIFT] & 0x80007FFFu)")], (7,)),
    "a page that is not mapped read as page 4095": (
        [(K, "return at >> 31 ? -1 : (int32_t)at;", 1, "return (int32_t)(at >> 31 ? at & 0xFFFFFu : at);")], (2, 3, 4, 7)),
    "the position after the last one read": ([(K, "(uint64_t)s < cap", 2, "(uint64_t)s <= cap")], (5, 6)),
    "a 32-bit offset of a row, by the sector": ([(K, "(uint64_t)(s < 0 ? 0 : s) * kvb", 1, "(uint32_t)(s < 0 ? 0 : s) * kvb")], (2,)),
    LINES + "a 32-bit offset of a row": ([(K, "(uint64_t)(s[i] < 0 ? 0 : s[i]) * kvb", 1, "(uint32_t)(s[i] < 0 ? 0 : s[i]) * kvb")], (2,)),
    "a 32-bit offset of a row, scalar": ([(K, "(uint64_t)s * kvb", 1, "(uint32_t)s * kvb")], (7,)),
    "entry 0's slot for all": ([(K, "row_at(p.slot, p.slot_stride, r / p.per)", 2, "row_at(p.slot, p.slot_stride, 0u)")], (3,)),
    "row 0 for the commit row": ([(K, "p.commit ? p.ctl->commit_row : blockIdx.x", 3, "p.commit ? 0u : blockIdx.x")], (4,)),
    "a row's last chunk left out": ([(K, "c0 + p.cpb : nchunks", 2, "c0 + p.cpb : nchunks - 1u")], ALL),
    "a selection read past its end": ([(K, "i < p.topk ? sel[i] : -1", 2, "sel[i]")], (3, 5, 6, 7)),
    "the fifth and the sixth line of a row not kept": (
        [(K, "n < 6u; n++) {\n    uint32_t* dst", 1, "n < 4u; n++) {\n    uint32_t* dst")], (1, 2)),
    LINES + "the sixth line of a row not kept": (
        [(K, "l < 6u; l++) {\n      const int32_t at", 1, "l < 5u; l++) {\n      const int32_t at")], (2,)),
    "a row not selected keeps its old bytes, scored": ([(K, "const bool ok = spos[lane] >= 0;", 1, "const bool ok = true;")], (2, 3, 4, 5)),
    "no barrier after the copy of the KV rows": ([(K, COPIED, 1, COPIED.replace("__syncthreads()", ""))], TC),
    "the second scale group's keys left out": (
        [(K, "if (ng > 1u) v = __fmaf_rn(sg[1][i], __uint_as_float(row[1]), v);", 1, "")], (1, 2, 3)),
    "the second scale group's keys left out, scalar": ([(K, "g < ng ? __uint_as_float", 1, "g < 1u ? __uint_as_float")], (7,)),
    "half the channels left out of a score": ([(K, "part[(kSmqaHeads + hh) * kChunk + lane]", 1, "0.0f")], TC),
    "the keys' scales for the values": ([(K, "hd / 2u + ng + g", 2, "hd / 2u + g")], ALL),
    "a score without 1/sqrt(hd)": ([(K, "p.scale = 1.0f / sqrtf((float)a->head_dim);", 1, "p.scale = 1.0f;")], ALL),
    "the weights' low halves left out": ([(K, "mma_bf16_acc(d[n], alo, b0, b1);", 1, "")], TC),
    "a sum of weights that keeps its old maximum": ([(K, "__fmaf_rn(z0, f, z)", 2, "__fadd_rn(z0, z)")], (1, 2, 5, 6, 7)),
    "values that keep their old maximum": (
        [(K, "acc[n][3] = __fmaf_rn(acc[n][3], f1, d[n][3]);", 1, "acc[n][3] = __fadd_rn(acc[n][3], d[n][3]);")], (1, 2)),
    "values that keep their old maximum, scalar": ([(K, "acc[h] = __fmul_rn(acc[h], run[2u * kSmqaHeads + h]);", 1, ";")], (6, 7)),
    "0/0 where nothing is selected": ([(K, "z > 0.0f ? acc[n][2u * k] / z : 0.0f", 1, "acc[n][2u * k] / z")], (2,)),
    "0/0 where nothing is selected, scalar": ([(K, "z > 0.0f ? acc[h] / z : 0.0f", 1, "acc[h] / z")], (7,)),
    "a merge that ignores the blocks' maxima": ([(K, "expf(__fsub_rn(wgt[b], mx))", 1, "1.0f")], (1, 3, 5, 6)),
    "a merge of 16 blocks at most": ([(K, "b0 < nb; b0 += 16u", 1, "b0 < 16u; b0 += 16u")], (1,)),
}

TRAP = "an instruction the emulator does not have"
CUT = "a load or a store of KV memory that holds no row of the case"
# How a load of a row that is not there ends: on a page without rows, among a page's other bytes, or outside the slots' arrays.
ASTRAY = (f"exit 9 {CUT}", f"exit {-signal.SIGABRT} cuda_emu: NaN in finite E4M3 pair (",
          f"exit {-signal.SIGABRT} cuda_emu: gather16 outside allocation (")
GATHER = "spk_ld_gather16((const void*)(a0 + piece), l2_policy)"
IN_PIECE = "    w[n] = s >= 0 && at[n] > -16"
SIXTH = "    if (n == 5u && s >= 0 && at[n] > -16 && at[n] < (int32_t)kvb) emu::no_instruction();\n"
# What must stop the emulator, never give a number: the edits, the message, and the cases that stop.
STOPS = {
    "another load with an L2 hint": ([(K, GATHER, 1, "spk_ld_stream16((const void*)(a0 + piece), l2_policy)")], TRAP, TC),
    "a load past L2's hints": ([(K, GATHER, 1, "spk_ld_block16((const void*)(a0 + piece))")], TRAP, TC),
    "createpolicy by hand": ([(K, "spk_l2_policy<SPK_L2HINT_K12>()", 1, "spk_l2_policy_evict_first()")], TRAP, TC),
    "a 16-byte load off its boundary": ([(K, GATHER, 1, GATHER.replace("a0 + piece", "a0 + piece + 4u"))],
                                        "gather16 needs a nonnull aligned address", TC),
    "a 16-byte load outside every slot's KV rows": ([(K, GATHER, 1, GATHER.replace("a0 + piece", "a0 + piece - ((uint64_t)1 << 46)"))],
                                                    "gather16 outside allocation", TC),
    "K11's conversion of E4M3": (
        [(K, "const uint32_t b0 = e4m3x2_to_bf16x2(w & 0xFFFFu)", 1, "const uint32_t b0 = e4m3x2_to_f16x2(w & 0xFFFFu)")], TRAP, TC),
}
# Which of K12's own paths the cases run: a trap on the path stops exactly these.
TRAPPED = "emu::no_instruction(); "
PATHS = {
    "KV rows by the sector": ([(K, "  uint4 w[6];\n", 1, "  " + TRAPPED + "uint4 w[6];\n")], TRAP, TC),
    "KV rows by the line": ([(K, "  uint32_t o[4], w[4][6];\n", 1, "  " + TRAPPED + "uint32_t o[4], w[4][6];\n")], TRAP, ()),
    LINES + "KV rows by the line": ([(K, "  uint32_t o[4], w[4][6];\n", 1, "  " + TRAPPED + "uint32_t o[4], w[4][6];\n")], TRAP, TC),
    "a sixth line of a KV row": ([(K, IN_PIECE, 1, SIXTH + IN_PIECE)], TRAP, (2,)),
    "a page table": (
        [(C, "  return t ? ((uint64_t)t[", 1, "  if (t) emu::no_instruction();\n  return t ? ((uint64_t)t[")], TRAP, (2, 3, 4, 7)),
    "a page that is not mapped": (
        [(K, "return at >> 31 ? -1", 1, "if (at >> 31) emu::no_instruction(); return at >> 31 ? -1")], TRAP, (2, 3, 4, 7)),
    "a chunk with nothing in it": (
        [(K, "    if (*flag == 0u) {\n", 1, "    if (*flag == 0u) {\n      " + TRAPPED + "\n")], TRAP, (2, 3, 5)),
    "a chunk with nothing in it, scalar": ([(K, "    if (!work) {\n", 1, "    if (!work) { " + TRAPPED + "\n")], TRAP, (6, 7)),
}
# Without effect here: griddepcontrol, __launch_bounds__, and which lines L2 evicts first. Wrong ones go unseen.
UNSEEN = [(K, "void __launch_bounds__(256, 2) k_smqa_tc", 1, "void __launch_bounds__(1, 1) k_smqa_tc"),
          (K, "spk_l2_policy<SPK_L2HINT_K12>()", 1, "spk_l2_policy<0>()"),
          (K, "k_smqa_merge(SmqaP p) {\n  spk_pdl_entry();\n", 1, "k_smqa_merge(SmqaP p) {\n\n")]
CONVERT = '"cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)codes)'
PACK = '"cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)'
UNKNOWN = "PTX that this wrapper does not know"
# PTX that must not build: its text, or its operands, or its place is none that launch.cpp binds.
UNBUILT = {
    "another conversion": ([(K, CONVERT, 2, CONVERT.replace("e4m3x2", "e5m2x2"))], UNKNOWN),
    "a conversion's operands the other way round": ([(K, PACK, 1, PACK.replace('(hi), "f"(lo)', '(lo), "f"(hi)'))], UNKNOWN),
    "another tensor core product": ([(K, "m16n8k16.row.col.f32.bf16.bf16.f32", 1, "m16n8k16.row.col.f32.f16.f16.f32")], UNKNOWN),
    "a fragment's registers in another order": ([(K, '"r"(a[1]), "r"(a[2])', 1, '"r"(a[2]), "r"(a[1])')], UNKNOWN),
    "one more PTX statement": ([(K, "  float* wgt = sm;\n", 1, '  asm("nop;");\n  float* wgt = sm;\n')], "'PTX_"),
}


def materialize(repo, crate):
    listed = {p.split("sparkplug-cuda/")[1]: h for h, p in (l.split() for l in (ADAPTER / "source.sha256").read_text().splitlines())}
    for path, blob in PINS.items():
        result = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", blob], capture_output=True, timeout=30)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != listed[path]:
            sys.exit(f"FAIL {path}: the repository does not have the pinned blob {blob}")
        (crate / path).parent.mkdir(parents=True, exist_ok=True)
        (crate / path).write_bytes(result.stdout)
    print(f"ok {len(PINS)} pinned files, unchanged")


def missing(result):
    """The headers a failed build lacks, or nothing if it failed for any other reason too."""
    names = set()
    for line in result.stderr.splitlines():
        if re.search(r"\berror:|undefined reference", line):
            found = [n for n in NEEDS if f" {n}: No such file" in line]
            if not found:
                return []
            names.update(found)
    return sorted(names)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k12-smqa-") as temp:
        out = Path(temp)
        crate = out / "good/crates/sparkplug-cuda"
        materialize(sys.argv[1], crate)
        lacking = [n for n in NEEDS if not (ROOT / "emu" / n).is_file()]
        if lacking:
            print("UNRESOLVED DEPENDENCY: this core has no " + " and no ".join(lacking) + ". No K12 case ran.")
            sys.exit(4)
        # The rest of the core and the adapter's runtime do not see K12: their objects serve every copy.
        objects = []
        for source in (ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp", ADAPTER / "runtime.cpp"):
            objects.append(out / f"{source.stem}.o")
            built = compile_in(crate, source, objects[-1], ["-c"])
            need(built.returncode == 0, f"{source.name} builds", built.stderr)
        for name, more in (("sector", []), ("line", ["-DSPK_L2HINT_K12=0"])):
            built = compile_in(crate, HERE / "launch.cpp", out / name, objects + more)
            need(built.returncode == 0, f"the unchanged K12 builds and links, KV rows by the {name}", built.stderr)

        table = cases()
        expected = [c.expected() for c in table]
        for number, (case, want) in enumerate(zip(table, expected), 1):
            stats = dict(values=0, out=0, off=0.0, ties=0)
            first = None
            runs = [(program, seed) for program in ("sector", "line") for seed in SEEDS]
            for program, case.seed in runs:
                got, wrong = play(out / program, [case])
                wrong = wrong or compare(case, want, got[0], stats)
                first = first or got and got[0]
                if wrong or got[0] != first:
                    sys.exit(f"FAIL {case.name}, by the {program}, seed {case.seed}: {wrong or 'other bits than the first run'}")
            case.seed = 1
            n = len(runs)
            print(f"ok case {number}, {case.name}: {stats['out'] // n} outputs, {stats['ties'] // n} of them near a tie"
                  + (f", {stats['values'] // n} FP32 values at most {stats['off']:.1e} off" if stats["values"] else "")
                  + f"; the same bits in {n} runs", flush=True)
            # A row of a window, of a batch or behind commit_row is the row alone, if the split is the same.
            if case.rows > 1:
                alone = {r: case.alone(r) for r in want}
                got, wrong = play(out / "sector", list(alone.values()))
                size, share = 2 * case.heads * case.hd, 4 * row_floats(case.heads, case.hd, case.split()[0]) if case.room else 0
                for i, (r, one) in enumerate(alone.items()):
                    same = not wrong and one.split() == case.split() and got[i]["status"] == 0 and (
                        got[i]["out"], got[i]["parts"]) == (first["out"][r * size:][:size], first["parts"][i * share:][:share])
                    if not same:
                        sys.exit(f"FAIL {case.name}: row {r} alone has other bits. {wrong or ''}")
                print(f"ok case {number}: each of its {len(alone)} rows has the same bits alone", flush=True)

        pair = table[2]
        for name, (change, status, message) in refusals(pair).items():
            case = copy.copy(pair)
            case.args = {k: v for k, v in change.items() if k not in ("null", "skewed", "skew")}
            for key in ("null", "skewed", "skew"):
                setattr(case, key, change.get(key, getattr(pair, key)))
            got, wrong = play(out / "sector", [case])
            if wrong:
                sys.exit(f"FAIL the refusal of {name}: {wrong}")
            want = dict(status=status, kept=1, said=message, launches=[], out=FILL16 * (pair.rows * pair.heads * pair.hd),
                        parts=FILL32 * pair.room)
            need(got[0] == want, f"refused, nothing launched or written: {name}", str(got[0])[:400])

        def stops_with(name, case, message, code=-signal.SIGABRT):
            _, wrong = play(out / "sector", [case])
            need(wrong and wrong.startswith(f"exit {code} {message}"), f"stops: {name}", str(wrong))

        case = copy.copy(pair)
        case.k11 = 1
        stops_with("a launch of K11", case, "cuda_emu: a launch of a kernel that is not K12's")
        case = copy.deepcopy(table[1])
        slot, at = case.slots[0], oracle.record(case.sel[0][5], MILLION, case.slots[0].table)
        slot.rows[at] = b"\x7F" + slot.rows[at][0][1:], None, None
        stops_with("a KV row with a NaN code", case, "cuda_emu: NaN in finite E4M3 pair (block ")
        case = copy.deepcopy(table[1])
        far = max(case.slots[0].rows)
        del case.slots[0].rows[far]  # nothing else is on its pages if the case has no other row near
        for near in [r for r in case.slots[0].rows if abs(r - far) < 256]:
            del case.slots[0].rows[near]
        stops_with("a KV row that is not there", case, CUT, 9)

        def changed(name, edits, more):
            """A copy of the kernel with these edits, built. Returns the program, and what went wrong."""
            copy_of = out / name / "crates/sparkplug-cuda"
            for path in PINS:
                (copy_of / path).parent.mkdir(parents=True, exist_ok=True)
                (copy_of / path).write_bytes((crate / path).read_bytes())
            for path, old, times, new in edits:
                text = (copy_of / path).read_text()
                if text.count(old) != times:
                    return None, f"FAIL {path} has {text.count(old)} places for: {old}"
                (copy_of / path).write_text(text.replace(old, new))
            built = compile_in(copy_of, HERE / "launch.cpp", out / name / "k12", objects + more)
            return out / name / "k12", f"FAIL the copy does not build: {built.stderr}" if built.returncode else None

        def broken(item):
            """The cases that find a fault: by a difference, or by a load of a KV row that is not there."""
            i, (name, (edits, finds)) = item
            program, wrong = changed(f"fault{i}", edits, ["-DSPK_L2HINT_K12=0"] if name.startswith(LINES) else [])
            if wrong:
                return name, wrong
            found = {}
            for number, (case, want) in enumerate(zip(table, expected), 1):
                got, wrong = play(program, [case])
                if wrong and not wrong.startswith(ASTRAY):
                    return name, f"FAIL {case.name}: it stopped for another reason: {wrong}"
                wrong = wrong.split(" (block")[0].split(" ", 2)[2] if wrong else compare(
                    case, want, got[0], dict(values=0, out=0, off=0.0, ties=0))
                if wrong:
                    found[number] = wrong
            if tuple(found) != finds:
                return name, f"FAIL found by cases {tuple(found)}, not {finds}: {found}"
            return name, f"cases {' '.join(map(str, found))}; {found[finds[0]]}"

        def stopped(item):
            """The cases that a copy stops, all with one message. The others must pass."""
            i, (name, (edits, message, cases_that_stop)) = item
            program, wrong = changed(f"stop{i}", edits, ["-DSPK_L2HINT_K12=0"] if name.startswith(LINES) else [])
            if wrong:
                return name, wrong
            stops = []
            for number, (case, want) in enumerate(zip(table, expected), 1):
                got, wrong = play(program, [case])
                if wrong and wrong.startswith(f"exit {-signal.SIGABRT} cuda_emu: {message} (block "):
                    stops.append(number)
                    continue
                wrong = wrong or compare(case, want, got[0], dict(values=0, out=0, off=0.0, ties=0))
                if wrong:
                    return name, f"FAIL {case.name}: {wrong}"
            if tuple(stops) != cases_that_stop:
                return name, f"FAIL stops cases {stops}, not {cases_that_stop}"
            return name, "cases " + " ".join(map(str, stops)) if stops else "no case"

        def unbuilt(item):
            """An edit that must not build, for the one reason given."""
            i, (name, (edits, reason)) = item
            _, wrong = changed(f"unbuilt{i}", edits, [])
            errors = [l for l in (wrong or "").splitlines() if re.search(r"\berror:", l)]
            return name, "" if errors and all(reason in l for l in errors) else f"FAIL {wrong or 'it builds'}"

        with ThreadPoolExecutor(4) as pool:
            for name, found in pool.map(broken, enumerate(FAULTS.items())):
                need(not found.startswith("FAIL"), f"found: {name} ({found})", found)
            for name, found in pool.map(stopped, enumerate({**STOPS, **PATHS}.items())):
                need(not found.startswith("FAIL"), (f"run by {found}: {name}" if name in PATHS else f"stops, {found}: {name}"), found)
            for name, found in pool.map(unbuilt, enumerate(UNBUILT.items())):
                need(not found, f"does not build: {name}", found)
            _, found = stopped((len(STOPS) + len(PATHS), ("unseen", (UNSEEN, TRAP, ()))))
            need(found == "no case", "not modelled, and a wrong one goes unseen: the wait for the grid before, the launch bound, "
                                     "the L2 policy", found)

        # Without one of the primitives this check must say so, and nothing else may pass for that.
        for name in NEEDS:
            core = out / f"without-{name}"
            shutil.copytree(ROOT / "emu", core)
            (core / name).unlink()
            result = compile_in(crate, HERE / "launch.cpp", out / "without", objects, core)
            need(result.returncode and missing(result) == [name], f"does not build without {name}, and for no other reason", result.stderr)
        (out / "other.cpp").write_text((HERE / "launch.cpp").read_text() + "int other = unknown;\n")
        result = compile_in(crate, out / "other.cpp", out / "without", objects)
        need(result.returncode and not missing(result), "another build error is not taken for a missing primitive", result.stderr)
    print("K12: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    main()

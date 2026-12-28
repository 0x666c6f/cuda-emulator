"""Which cutoff rule do the emulator's FP16 and scaled E4M3 MMAs follow, frame by frame? Exact integers, no emulator code.

A rule says how many places below the largest addend survive before the exact sum: grid24, grid25 and grid26 count from the
largest exponent of an addend that is not normalized first, norm25 from the largest normalized one. EMULATOR names the rule
that emu/tensor_sum.h states today. This checks the emulator against that statement. It says nothing about a GB10."""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

EMULATOR = "grid25"
RULES = {"grid25": (25, False), "grid24": (24, False), "grid26": (26, False), "norm25": (25, True)}
SELECTORS = [None, (0, 0, 0, 0), (1, 1, 2, 3), (3, 0, 1, 2), (2, 1, 3, 1)]  # byte-a, thread-a, byte-b, thread-b; None is FP16
# What the kernel's selector faults compile in: another byte-a, thread-b, thread-a, and byte-b. A wrong byte-b alone reads
# scales that give subnormal results, whose cutoff is not measured, so the last set has another thread-a as well.
WRONG = [None, (1, 0, 0, 0), (1, 1, 2, 0), (3, 1, 1, 2), (2, 0, 0, 1)]
SCHEDULES = [(b, w) for b in ("ascending", "descending", "seeded:17")
             for w in ("ascending", "descending", "seeded:17", "interleaved:17", "interleaved:73")]
INPUT = "61ac7c8ce96db516eb20afb02f12f1c95a55380fd951c00b2d86955baf28c193"
EXPECTED = {  # 11600 bytes each, made with exact fractions by a separate program before this test existed
    "grid25": "4ec675c74863676d2e03520fcd287fef0c135532de939a154eab43871c55a7af",
    "grid24": "7eaa0df8cd7f0179615898d1a5edaadba7cf25b022fde8b1b5790c42c1ce9d21",
    "grid26": "92bdfd45f4c1ccfb17e50f2fc070b6ab4dc2a0de0c24a55df22f635da69c0f65",
    "norm25": "bc8735c14c4f3b5e788aa0e350d09057fa18c33094ecb909c16729bcc6e52979"}
DONE, REFUSED, POISON, ALL = 0x600D600D, 0xBAD05E1E, 0xA5A5A5A5, 0xFFFFFFFF
CASE, COPY, TURNS = 580, 2900, 30
POINT = 300  # values are integers in units of 2**-300
NOT_COVERED = ["which rule a GB10 follows", "the PTX text of the instructions: the emulator's functions stand in for it",
               "NaN and infinity operands, NaN scales, results past FP32", "subnormal FP32 C or result",
               "other packed BF16 conversions than round to nearest"]


def code(sel):
    return 0xFFFF if sel is None else sum(v << 4 * i for i, v in enumerate(sel))


def number(bits, ebits, mbits):
    """(value, exponent) of a small float."""
    bias, field = (1 << ebits - 1) - 1, bits >> mbits & (1 << ebits) - 1
    low = bits & (1 << mbits) - 1
    if field == (1 << ebits) - 1 and (ebits == 5 or low == 7):
        raise ValueError("no finite operand")
    exponent = max(field, 1) - bias
    value = (low + (1 << mbits if field else 0)) << POINT + exponent - mbits
    return -value if bits >> ebits + mbits else value, exponent


def height(value):
    return abs(value).bit_length() - 1 - POINT


def shorten(value, last):
    """Toward zero to a multiple of 2**last."""
    drop = max(last + POINT, 0)
    kept = abs(value) >> drop << drop
    return -kept if value < 0 else kept


def fp32(value):
    if not value:
        return 0
    last = max(height(value) - 23, -149)
    if last > 104:
        raise ValueError("past FP32")
    return (value < 0) << 31 | (last + 149 << 23) + (abs(value) >> last + POINT)


def bf16(value):
    if not value:
        return 0
    last = max(height(value) - 7, -133)
    q, rest = divmod(abs(value), 1 << last + POINT)
    q += 2 * rest > 1 << last + POINT or (2 * rest == 1 << last + POINT and q % 2)
    return (value < 0) << 15 | (last + 133 << 7) + q


def mma(words, sel, c, rule):
    """C + A B of 32 lanes x 8 words: 128 values, row by row."""
    keep, normalized = RULES[rule]
    size, form = (2, (5, 10)) if sel is None else (4, (4, 3))
    a, b = [{} for _ in range(16)], [{} for _ in range(8)]
    row_scale, column_scale = [127] * 16, [127] * 8
    for lane in range(32):
        quad, t = divmod(lane, 4)
        reg = words[8 * lane:8 * lane + 8]
        for r in range(6):
            to, half = (a[quad + 8 * (r % 2)], r // 2) if r < 4 else (b[quad], r - 4)
            for j in range(size):
                bits = reg[r] >> 32 // size * j & (1 << 32 // size) - 1
                to[size * (t + 4 * half) + j] = number(bits, *form)
        if sel:
            if t // 2 == sel[1]:
                row_scale[quad + 8 * (t % 2)] = reg[6] >> 8 * sel[0] & 255
            if t == sel[3]:
                column_scale[quad] = reg[7] >> 8 * sel[2] & 255
    if 255 in row_scale + column_scale:
        raise ValueError("NaN scale")
    result = []
    for i in range(128):
        m, n = divmod(i, 8)
        scale = row_scale[m] + column_scale[n] - 254
        terms = []
        for k, (x, p) in a[m].items():
            y, q = b[n][k]
            if x and y:
                v = x * y >> POINT - scale  # exact: products end far above 2**-300
                terms.append((v, height(v) if normalized else p + q + scale))
        if c[i]:
            terms.append((c[i], height(c[i])))
        last = max((e for _, e in terms), default=0) - keep
        s = sum(shorten(v, last) for v, _ in terms)
        if s and height(s) < -126:
            raise ValueError("subnormal result")
        result.append(shorten(s, height(s) - 23) if s else 0)
    return result


def results(frames, sel, rule):
    """The 3 x 192 result words of a case."""
    out, d = [], None
    for k, words in enumerate(frames):
        d = mma(words, sel, d if k == 2 else [0] * 128, rule)
        h = [bf16(v) for v in d]
        out.append([fp32(v) for v in d] + [h[i] | h[i + 1] << 16 for i in range(0, 128, 2)])
    return out


def exchanged(words, i, j):
    order = list(range(32))
    order[i], order[j] = j, i
    return [w for lane in order for w in words[8 * lane:8 * lane + 8]]


def apart(got, want):
    """How many FP32 words and how many BF16 halves differ."""
    pairs = [g ^ w for g, w in zip(got[128:], want[128:], strict=True)]
    return [sum(g != w for g, w in zip(got[:128], want[:128])), sum((p & 0xFFFF != 0) + (p >> 16 != 0) for p in pairs)]


def main(program):
    data = (Path(__file__).parent / "inputs.bin").read_bytes()
    if sha256(data).hexdigest() != INPUT:
        raise ValueError("other inputs")
    x = struct.unpack("<3860I", data)
    frames = [[list(x[20 + 256 * (3 * c + k):][:256]) for k in range(3)] for c in range(5)]
    status = [[DONE, code(s), code(s), ALL] for s in SELECTORS]
    want = {rule: [results(f, s, rule) for f, s in zip(frames, SELECTORS)] for rule in RULES}
    for rule, cases in want.items():
        raw = struct.pack("<2900I", *(w for s, case in zip(status, cases) for w in s + sum(case, [])))
        if sha256(raw).hexdigest() != EXPECTED[rule]:
            raise ValueError((rule, "differs from the frozen expectation"))

    def run(mode, block, warp, stdin=data, code=0):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
        p = subprocess.run([program, str(mode)], env=env, input=stdin, capture_output=True, timeout=10)
        if p.returncode != code or p.stderr or (code and p.stdout):
            raise RuntimeError((mode, block, warp, p.returncode, p.stderr))
        return p.stdout

    def cases(raw):
        """[(status, three frames)] of both copies, and the order in which the MMAs ran."""
        if len(raw) != 8 * COPY + 32 or raw[-2:] != b"\xa5\xa5":
            raise ValueError(f"output length {len(raw)}")
        y = struct.unpack(f"<{2 * COPY}I", raw[:8 * COPY])
        copies = [[(list(y[o:o + 4]), [list(y[o + 4 + 192 * k:][:192]) for k in range(3)])
                   for o in range(COPY * n, COPY * (n + 1), CASE)] for n in range(2)]
        if copies[0] != copies[1]:
            raise ValueError("the two warps that ran a case disagree")
        return copies[0], raw[8 * COPY:-2]

    def every(mode, stdin=data):
        """The one result of all schedules, and the distinct orders."""
        seen = [cases(run(mode, *s, stdin)) for s in SCHEDULES]
        if any(got != seen[0][0] for got, _ in seen):
            raise ValueError((mode, "the result depends on the schedule"))
        return seen[0][0], {order for _, order in seen}

    # Clean: the per-frame distance to each rule, then the rules that hold in all frames of all cases.
    got, orders = every(0)
    table = [{rule: [apart(got[c][1][k], want[rule][c][k]) for k in range(3)] for rule in RULES} for c in range(5)]
    follows = [rule for rule in RULES if all(d == [0, 0] for case in table for d in case[rule])]
    if [s for s, _ in got] != status or follows != [EMULATOR]:
        raise ValueError(f"the emulator follows {follows or 'no known rule'}, tensor_sum.h states {EMULATOR}; {table}")
    for order in orders:
        if sorted(order) != list(range(TURNS)) or any(order.index(i) > order.index(i + 1) for i in range(TURNS) if i % 3 < 2):
            raise ValueError("a frame is missing, repeated or early")
    if len(orders) < 6 or not any(a // 3 != b // 3 and a // 6 == b // 6 and a % 3 < 2 for o in orders for a, b in zip(o, o[1:])):
        raise ValueError("the schedules did not interleave the warps")

    # Faults: every word as the integers predict for that fault, and in every frame unlike every rule.
    faults = {}
    for name, mode, moved, compiled in (("lanes_22_29", 1, [[exchanged(w, 22, 29) for w in f] for f in frames], SELECTORS),
                                        ("selector_forced", 3, frames, WRONG)):
        bad, _ = every(mode)
        for c in range(5):
            stated = [DONE if compiled[c] == SELECTORS[c] else REFUSED, code(compiled[c]), code(SELECTORS[c]), ALL]
            if bad[c] != (stated, results(moved[c], compiled[c], EMULATOR)):
                raise ValueError((name, c, "not the predicted fault"))
        hit = [c for c in range(5) if bad[c] != got[c]]
        if hit != ([0, 1, 2, 3, 4] if mode == 1 else [1, 2, 3, 4]):
            raise ValueError((name, hit))
        faults[name] = {c: {rule: [apart(bad[c][1][k], want[rule][c][k]) for k in range(3)] for rule in RULES} for c in hit}
        if any(0 in d for case in faults[name].values() for rule in case.values() for d in rule):
            raise ValueError((name, "a frame hides the fault", faults[name]))

        if mode == 3:  # byte-b takes part in the last set
            other = results(frames[4], WRONG[4][:2] + SELECTORS[4][2:], EMULATOR)
            if any(0 in apart(bad[4][1][k], other[k]) for k in range(3)):
                raise ValueError("a wrong byte-b does not show")

    # Refusals: no result word is written.
    untouched = [[POISON] * 192] * 3
    refused, _ = every(2)
    if refused != [got[0]] + [([REFUSED, code(WRONG[c]), code(SELECTORS[c]), ALL], untouched) for c in range(1, 5)]:
        raise ValueError("a wrong selector was not refused")
    broken = bytearray(data)
    broken[16 * 2] ^= 1
    refused, _ = every(0, bytes(broken))
    if refused != [(([REFUSED] + status[2][1:]), untouched) if c == 2 else got[c] for c in range(5)]:
        raise ValueError("a damaged header was not refused")
    for stdin in (data[:-4], data + b"\0"):
        run(0, *SCHEDULES[0], stdin, 3)
    print(json.dumps({"emulator_follows": follows, "states_device_rule": False, "schedules": len(SCHEDULES),
                      "distinct_orders": len(orders), "expected_sha256": EXPECTED,
                      "differences_fp32_bf16_by_frame": table, "faults": faults,
                      "refused": ["wrong selector", "damaged header", "short input", "long input"],
                      "not_covered": NOT_COVERED}, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])

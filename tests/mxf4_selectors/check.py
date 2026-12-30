"""MXFP4 m16n8k64. Generate from logical coordinates and compare all four words of every lane."""
import itertools
import os
import resource
import signal
import struct
import subprocess
import sys

SELECT = tuple(itertools.product((0, 2), range(2), (0, 2), range(4)))
MAG = (0, 1, 2, 3, 4, 6, 8, 12)  # E2M1 in halves
NAN = 0x7fffffff  # emulator's canonical result for a selected UE8M0 255
ENV = dict(os.environ, CUDA_EMU_BLOCK_ORDER="ascending", CUDA_EMU_WARP_ORDER="ascending")
DIAGNOSTIC = b"cuda_emu: MXFP4 requires p1::emu_rounding 0 or 1 (block 0.0.0, thread 31, warp 0, lane 31)\n"


def word(n):
    """Integer n in units of 1/256. No rounding needed, including on the way to a sum."""
    if not n:
        return 0
    if abs(n) >= 1 << 24:
        raise ValueError(n)
    e = abs(n).bit_length() - 1
    return ((n < 0) << 31) | ((e + 119) << 23) | ((abs(n) << (23 - e)) & 0x7fffff)


def output(at):
    # Gather in register order, independently of placing logical C below.
    return struct.pack("<128I", *(at(l // 4 + 8 * (r // 2), 2 * (l % 4) + r % 2)
                                   for l in range(32) for r in range(4)))


def empty():
    return [[0] * 6 + [0x81818181, 0x82828282] + [0] * 4 for _ in range(32)]


def packet(s, lanes):
    return struct.pack("<385I", SELECT.index(s), *(w for lane in lanes for w in lane))


def where(s, side, index, half):
    ba, ta, bb, tb = s
    if side == "A":
        pair = ((0, 1), (2, 3))[ta]
        return 4 * (index % 8) + pair[index // 8], 6, ba + half
    return 4 * index + tb, 7, bb + half


def scales(lanes, s, value):
    for side, size in (("A", 16), ("B", 8)):
        for f in range(size):
            for h in range(2):
                lane, reg, byte = where(s, side, f, h)
                mask = 255 << (8 * byte)
                lanes[lane][reg] = (lanes[lane][reg] & ~mask) | (value(side, f, h) << (8 * byte))


def run(exe, mode, data):
    return subprocess.run([exe, str(mode)], input=data, capture_output=True, timeout=15, env=ENV)


def modes(exe):
    # One product, one affected D. The other 127 words are +0.
    lanes = [[0] * 6 + [0x7f7f7f7f] * 2 + [0] * 4 for _ in range(32)]
    lanes[0][0] = lanes[0][4] = 1  # 0.5 * 0.5
    lanes[0][8] = 0x3f800000
    low, high = (packet(s, lanes) for s in (SELECT[0], SELECT[-1]))
    for mode, data in enumerate((low, high)):
        p = run(exe, mode, data)
        if p.returncode or p.stderr or p.stdout != struct.pack("<I508x", 0x3fa00000):
            raise ValueError(("legal mode", mode, p.returncode, p.stderr, p.stdout[:4]))

    # A selected NaN scale must not mask a bad mode either.
    lanes[0][6] |= 255
    poison = packet(SELECT[0], lanes)
    failures = []
    unchanged = struct.pack("<I508x", 0x3f800000)
    nan_row = output(lambda i, j: NAN if i == 0 else 0)
    for mode, data, old in ((-1, low, unchanged), (2, high, unchanged), (2, poison, nan_row)):
        p = run(exe, mode, data)
        if p.returncode != -signal.SIGABRT or p.stdout or p.stderr != DIAGNOSTIC:
            if p.returncode == 0 and not p.stderr and p.stdout == old:
                failures.append((mode, "NaN row" if data == poison else "unchanged C"))
            else:
                raise ValueError(("unexpected refusal", mode, p.returncode, len(p.stdout), p.stderr))
    if failures:
        raise SystemExit(f"MXFP4 returned 512 bytes instead of refusing: {failures}")
    print("MXFP4: 2 legal frames, 3 exact refusals")


def bias(i, j):
    return 8 * i + j + 1


def dense(s):
    # Each strip contains all 16 bit patterns. Use different permutations on the two sides.
    a = [[(k * (2 * i + 1) + 3 * i + k // 16) % 16 for k in range(64)] for i in range(16)]
    b = [[(k * (2 * j + 3) + 5 * j + 3 * (k // 16)) % 16 for k in range(64)] for j in range(8)]

    def exp(side, f, h):
        return ((f + 2 * h) % 3 if side == "A" else (2 * f + h + 1) % 3) - 1

    def halves(code):
        return (-1 if code & 8 else 1) * MAG[code & 7]

    def at(i, j):
        total = bias(i, j)
        for k in range(64):
            shift = 6 + exp("A", i, k // 32) + exp("B", j, k // 32)
            total += (halves(a[i][k]) * halves(b[j][k])) << shift
        return word(total)

    lanes = empty()
    for data, right in ((a, False), (b, True)):
        for f, strip in enumerate(data):
            for k, code in enumerate(strip):
                lane = 4 * (f % 8) + (k // 8) % 4
                reg = 4 + k // 32 if right else 2 * (k // 32) + f // 8
                lanes[lane][reg] |= code << (4 * (k % 8))
    for i in range(16):
        for j in range(8):
            lanes[4 * (i % 8) + j // 2][8 + 2 * (i // 8) + j % 2] = word(bias(i, j))
    scales(lanes, s, lambda side, f, h: 127 + exp(side, f, h))
    return packet(s, lanes), output(at)


def marker(s, unused_nan=False):
    # Physical anchors at the first and last nibbles, independent of the dense packer.
    lanes = empty()
    for l, row in enumerate(lanes):
        if l % 4 == 0:
            row[0] = row[1] = row[4] = 2
        if l % 4 == 3:
            row[2] = row[3] = row[5] = 0x40000000
        if unused_nan:
            row[6] = row[7] = 0xffffffff
        first = 2 * l + 1
        row[8:] = [word(first + d) for d in (0, 1, 64, 65)]
    scales(lanes, s, lambda side, f, h: 127 + h)
    return lanes


def answer(total=17, row=None, col=None, delta=0):
    def at(i, j):
        hit = (row is None or row == i) and (col is None or col == j)
        if hit and delta is None:
            return NAN
        return word(256 * (total + (delta if hit else 0)) + bias(i, j))
    return output(at)


def ties(s):
    # C = 1. Both k0 and k1 contribute 2^-24. Only sequential addition ties twice.
    lanes = empty()
    for l, row in enumerate(lanes):
        if l % 4 == 0:
            row[0] = row[1] = row[4] = 0x22
        row[8:] = [0x3f800000] * 4
    scales(lanes, s, lambda side, f, h: 103 if side == "A" and h == 0 else 127)
    return packet(s, lanes)


def cases(s):
    yield "dense", *dense(s)
    lanes = marker(s)
    x = packet(s, lanes)
    yield "base", x, answer()
    yield "ignored", packet(s, marker(s, True)), answer()

    # Each selected byte owns exactly one half of one row or column. Double only that contribution.
    for side, size in (("A", 16), ("B", 8)):
        for f in range(size):
            strip = {"row" if side == "A" else "col": f}
            for h in range(2):
                l, r, byte = where(s, side, f, h)
                offset = 4 + 48 * l + 4 * r + byte
                for val, delta in ((128 + h, (1, 16)[h]), (255, None)):
                    changed = bytearray(x)
                    changed[offset] = val
                    yield (side, f, h, val), bytes(changed), answer(delta=delta, **strip)

    # Real alternate instantiations consuming the unchanged packet body, one selector field at a time.
    for index, choices in enumerate(((0, 2), (0, 1), (0, 2), (0, 1, 2, 3))):
        for v in choices:
            if v != s[index]:
                other = s[:index] + (v,) + s[index+1:]
                yield ("wrong", other), packet(other, lanes), answer(36 if index < 2 else 72)
    for wrong in ("A", "B"):
        y = marker(s)
        scales(y, s, lambda side, f, h: 128 - h if side == wrong else 127 + h)
        yield "reverse " + wrong, packet(s, y), answer(10)

    y = marker(s)
    y[0][1], y[1][1] = y[1][1], y[0][1]  # row 8, k0 -> k8
    yield "lane A", packet(s, y), answer(row=8, delta=-1)
    y = marker(s)
    y[31][5] ^= 0x80000000  # column 7, k63
    yield "sign B", packet(s, y), answer(col=7, delta=-32)
    y = marker(s)
    y[0][8] = word(257)
    yield "one C", packet(s, y), answer(row=0, col=0, delta=1)
    # UE8M0 0 is finite. Paired opposite extremes keep the scale product at one.
    y = marker(s)
    scales(y, s, lambda side, f, h: 254 * (h if side == "A" else 1 - h))
    yield "endpoints", packet(s, y), answer(5)


def selectors(exe):
    frames = 0
    for s in SELECT:
        common = list(cases(s))
        tie = ties(s)
        data = b"".join(x for _, x, _ in common) + tie
        if len(common) != 111 or len(data) != 1540 * 112:
            raise ValueError("case inventory")
        for mode, result in ((0, 0x3f800001), (1, 0x3f800000), ("grouped", 0x3f800001)):
            batch = common + [("ties", tie, struct.pack("<I", result) * 128)]
            p = run(exe, mode, data)
            if p.returncode or p.stderr or len(p.stdout) != 512 * len(batch):
                raise ValueError((s, mode, p.returncode, p.stderr, len(p.stdout)))
            for n, (label, _, expected) in enumerate(batch):
                got = p.stdout[512*n:512*(n+1)]
                if got != expected:
                    k = next(i for i in range(128) if got[4*i:4*i+4] != expected[4*i:4*i+4])
                    lane, reg = divmod(k, 4)
                    raise ValueError((s, mode, label, lane, reg, got[4*k:4*k+4].hex(), expected[4*k:4*k+4].hex()))
            frames += len(batch)
    print(f"MXFP4: {len(SELECT)} selectors, 2 modes and grouped, {frames} frames, {128*frames} words")


if __name__ == "__main__":
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    {"modes": modes, "selectors": selectors}[sys.argv[2]](sys.argv[1])

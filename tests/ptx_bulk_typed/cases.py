# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FOLDER   writes forms.inc, sends.inc and values.bin for typed.cu. expected() works out from the text of PTX what must come out: a store brings the bits, whatever the type, and an addition of 64 bits wraps"""
import random, struct, sys
SIZE, LANES, ROUNDS, GUARD = 4, 32, 8, 16; PLACE = LANES * 4 + 2 * GUARD
STORES = [(n, t) for n in (1, 2, 4) for t in ('u32', 's32', 'f32', 'u64', 's64', 'f64') if n < 4 or t[1:] == '32']; ADDS = ['s64', 'u64']
NAMES = [f"st.async.{'' if n == 1 else f'v{n}.'}{t}" for n, t in STORES] + [f'red.async.add.{t}' for t in ADDS]
C = {'u32': ('r', 'U'), 's32': ('r', 'int32_t'), 'f32': ('f', 'float'), 'u64': ('l', 'L'), 's64': ('l', 'int64_t'), 'f64': ('d', 'double')}
S32 = [0x7F800001, 0xFFBFFFFF, 0x7FC12345, 0xFFFFFFFF, 0x7F800000, 0xFF800000, 0x80000000, 0, 1, 0x807FFFFF, 0x7FFFFFFF]  # NaNs that signal and that do not, infinities, zeros, subnormal numbers
S64 = [0x7FF0000000000001, 0xFFF7FFFFFFFFFFFF, 0x7FF8000012345678, 0xFFFFFFFFFFFFFFFF, 0x7FF0000000000000, 0x8000000000000000, 0, 1, 0x800FFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFF, 0x100000000]


def wide(form): return (STORES[form][1] if form < len(STORES) else ADDS[form - len(STORES)])[1:] == '64'
def size(form): return STORES[form][0] * (8 if wide(form) else 4) if form < len(STORES) else 8
def make():
    """Four words for each lane, of each round, block and form"""
    rng, out = random.Random(20261230), []
    for form in range(len(NAMES)):
        for _ in range(SIZE * ROUNDS * LANES):
            if wide(form): out += [w for _ in range(2) for v in [rng.choice(S64) if rng.random() < .5 else rng.getrandbits(64)] for w in (v & 0xFFFFFFFF, v >> 32)]
            else: out += [rng.choice(S32) if rng.random() < .5 else rng.getrandbits(32) for _ in range(4)]
    return out
def packed(words): return struct.pack(f'<{len(words)}I', *words)
def forms(): return f'constexpr U kSize = {SIZE}, kLanes = {LANES}, kRounds = {ROUNDS}, kPlace = {PLACE}, kForms = {len(NAMES)}, kStores = {len(STORES)};\n__constant__ const U kBytes[] = {{{", ".join(str(size(f)) for f in range(len(NAMES)))}}};\n'
def sends():
    out = []
    for i, name in enumerate(NAMES):
        n, t = STORES[i] if i < len(STORES) else (1, ADDS[i - len(STORES)]); c, kind = C[t]; what = ', '.join(f'%{k + 1}' for k in range(n))
        op = f"st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.{'' if n == 1 else f'v{n}.'}{t}" if i < len(STORES) else f'red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.{t}'
        out.append(f'SEND({i}, asm volatile("{op} [%0+16], {what if n == 1 else "{" + what + "}"}, [%{n + 1}];" : : "r"(to), ' + ', '.join(f'"{c}"((({"const " + kind}*)v)[{k}])' for k in range(n)) + ', "r"(word) : "memory"))')
    return '\n'.join(out) + '\n'
def expected(words):
    out = []
    for form in range(len(NAMES)):
        for rank in range(SIZE):
            for r in range(ROUNDS):
                place = [0xA5A50000 + r * 256 + i for i in range(PLACE)]; block = form * SIZE + (rank - 1) % SIZE
                for t in range(LANES):
                    v = words[((block * ROUNDS + r) * LANES + t) * 4:][:4]
                    if form < len(STORES): place[GUARD + 4 * t:GUARD + 4 * t + size(form) // 4] = v[:size(form) // 4]
                    else:
                        at = GUARD + 4 * (t % 8); s = (place[at] | place[at + 1] << 32) + (v[0] | v[1] << 32); place[at:at + 2] = [s & 0xFFFFFFFF, s >> 32 & 0xFFFFFFFF]
                out += place + [0, 1, 0xDEADBEEF, 0xDEADBEEF]
    return struct.pack(f'<{len(out)}I', *out)


if __name__ == '__main__':
    import pathlib
    to = pathlib.Path(sys.argv[1]); (to / 'forms.inc').write_text(forms()); (to / 'sends.inc').write_text(sends()); (to / 'values.bin').write_bytes(packed(make()))

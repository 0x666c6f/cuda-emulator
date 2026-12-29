# SPDX-License-Identifier: Apache-2.0
"""Identify numerical signatures on a bounded set of finite MXFP4 inputs."""
import hashlib
import itertools
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check
import joint_cases

SELECT = {'mx_lo': check.SELECT[0], 'mx_hi': check.SELECT[-1]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


RULES = ('serial', 'halves', 'single', 'cut25', 'stepZ', 'exactZ', 'cut26',
         'ceil', 'hstep', 'hmix', 'endRN', 'normT', 'zeroT')
ORDERS = ('direct', 'swapped')
LABELS = tuple(o+'.'+r for o in ORDERS for r in RULES)
CASES = ('split', 'edge', 'dense', 'marker', 'joint0', 'joint1')
KEYS = {side+'.'+case: ('mx_'+side, case) for side in ('lo', 'hi') for case in CASES}
COORD = [(lane//4+8*(reg//2), 2*(lane%4)+reg%2) for lane in range(32) for reg in range(4)]
PINS = {
    'lo.split': 'aecb69db36402a3df8de156b85904056c36498a64e8f83683bef0eca1f2e91cf',
    'hi.split': 'b9ef8b3a788bd5331290d8f78a1f2a9c467f33889de102f6f7315f13ca13fd10',
    'lo.edge': '8177efdfccd959e76530b8f93b2c588e9cf2a5cdd692229dbcc97a932c26b148',
    'hi.edge': '913e37f9abc8b6bad6eabce6a0b962452c429f842c4e0d11d4616767d98d9283',
}
Q = 96
MAG = (0, 1, 2, 3, 4, 6, 8, 12)


def top(x):
    return abs(x).bit_length() - 1 - Q


def trim(x, shift, how='z'):
    if not x or shift <= 0:
        return x
    unit = 1 << shift
    q, rem = divmod(abs(x), unit)
    if how == 'rn' and (2*rem > unit or (2*rem == unit and q % 2)):
        q += 1
    if how == 'up' and rem and x > 0:
        q += 1
    return (-q if x < 0 else q) * unit


def rnd(x, precision=24, how='rn'):
    return trim(x, abs(x).bit_length()-precision, how)


def word(x):
    if not x:
        return 0
    e = top(x)
    require(-126 <= e <= 127 and e+Q >= 23 and rnd(x) == x, 'not a normal exact word')
    return ((x < 0) << 31) | ((e+127) << 23) | ((abs(x) >> (e+Q-23)) & 0x7fffff)


def decode(w):
    if not w:
        return 0
    e = ((w >> 23) & 255) - 127
    require(-126 <= e <= 127 and Q+e >= 23, 'C domain')
    x = ((w & 0x7fffff) + 0x800000) << (Q+e-23)
    return -x if w >> 31 else x


def rules(c, items):
    """[(exact integer product, raw exponent)] includes all 64 K slots, including zeros."""
    terms = [v for v, e in items]
    h, k = sum(terms[:32]), sum(terms[32:])
    require(rnd(h, 53) == h and rnd(k, 53) == k, 'half')
    serial = step = c
    for v in terms:
        if v:
            require(rnd(v) == v, 'product')
            serial, step = rnd(serial+v), rnd(step+v, how='z')
    exact = h+k+c
    base = [top(c)] if c else []
    t = max(base+[e for v, e in items if v], default=0)
    normalized = max(base+[top(v) for v in terms if v], default=0)
    zeros = max(base+[e for _, e in items])

    def grid(exponent, width=25, final='z'):
        step = Q+exponent-width
        require(step >= 0, 'too fine')
        kept = trim(c, step) + sum(trim(v, step) for v in terms)
        return rnd(kept, how=final)

    out = (serial, rnd(rnd(c+rnd(h+k, 53), 53)), rnd(exact), grid(t),
           step, rnd(exact, how='z'), grid(t, 26), rnd(exact, how='up'),
           rnd(rnd(c+h)+k), rnd(rnd(c+rnd(h+k), 53)), grid(t, final='rn'),
           grid(normalized), grid(zeros))
    return tuple(word(x) for x in out)


def predict(image, selector, order, grouped=False):
    """Read the input as registers. Do not feed reference values back to the caller."""
    require(len(image) == 1536 and order in ORDERS, 'packet')
    lanes = list(struct.iter_unpack('<12I', image))
    ba, ta, bb, tb = selector

    def scale(lane, reg, shift):
        x = (lanes[lane][reg] >> (8*shift)) & 255
        require(x != 255, 'NaN scale')
        return x-127

    outputs = []
    for pos, (i, j) in enumerate(COORD):
        c = decode(lanes[pos//4][8+pos%4])
        sa = 4*(i%8)+2*ta+((i//8) ^ (order == 'swapped'))
        sb = 4*j+tb
        items = []
        scales = []
        for h in range(2):
            s = scale(sa, 6, ba+h) + scale(sb, 7, bb+h)
            require(Q+s >= 2, 'scale')
            for n in range(32):
                a = (lanes[4*(i%8)+n//8][i//8+2*h] >> (4*(n%8))) & 15
                b = (lanes[4*j+n//8][4+h] >> (4*(n%8))) & 15
                e = s + max(0, (a & 7)//2-1) + max(0, (b & 7)//2-1)
                m = MAG[a & 7]*MAG[b & 7]
                items.append(((-m if (a ^ b) & 8 else m) << (Q+s-2), e))
            if any(v for v, _ in items[-32:]):
                scales.append(s)
        if grouped:
            # This suite has only normal results or exact zeros. All products
            # and the group grid fit in integer units of 2^-96.
            width = Q + max(scales + ([top(c)] if c else []), default=0) - 35
            require(width >= 0, 'group grid')
            groups = [sum(v for v, _ in items[k:k+16]) for k in range(0, 64, 16)]
            total = sum(trim(v, width) for v in groups + [c])
            outputs.append((word(rnd(total, how='z')),))
        else:
            outputs.append(rules(c, items))
    return tuple(struct.pack('<128I', *col) for col in zip(*outputs))


def arithmetic(side, case):
    # The first lane of each quad holds all nonzero nibbles.
    lanes = [[0]*6 + [0x82828282, 0x83838383] + [0]*4 for _ in range(32)]
    upper = side == 'hi'
    for g in range(8):
        if case == 'split':
            a = ((0x34, 0x34, 0xe5, 0x5e00) if g < 3 else
                 (0x22, 3, 0, 0) if g == 3 else (2, 4, 0x20, 0x30))
            b = (0x22, 0x3223 if g % 2 else 0x5445)
            sa = ([0x7f68]*2 if g < 3 else [0x7f67]*2 if g == 3 else [0x807f, 0x8281])
            sb = 0x807f if g % 2 else 0x7f7f
        else:
            a = [(2, 10, 0, 0), (2, 10, 2, 10), (2, 10, 2, 10),
                 (0xb30, 0x3b0, 2, 10), (2, 10, 0, 0), (10, 2, 0, 0),
                 (0xa20, 0x2a0, 2, 10), (2, 2, 0, 0)][g]
            b = (0x332, 0x62)
            sa = ([0x6666, 0x6767, 0x677f, 0x667f, 0x7f66, 0x6464, 0x647f][g:g+1]*2
                  if g < 7 else [0x7f7f, 0x7f81])
            sb = 0x7f7f
        lanes[4*g][:6] = a+b
        for h, val in enumerate(sa):
            lanes[4*g+2*upper+h][6] = (val << 16 | 0x8282) if upper else (0x82820000 | val)
        lanes[4*g+3*upper][7] = (sb << 16 | 0x8383) if upper else (0x83830000 | sb)
        for t in range(4):
            if case == 'split':
                if g < 4:
                    c = [0xa1800000 if g < 3 else 0x3f800000]*4
                else:
                    n = 1 + 64*upper + 8*(g-4) + 2*t
                    c = [check.word(n+d) for d in (0, 1, 32, 33)]
            elif g == 7:
                c = [0x40400000 if upper else 0x40000000]*4
            else:
                x = (1, 1, -1, 0, 0, 1, 0)[g]
                c = [check.word(256*x)]*2 + [check.word(-256*x)]*2
            lanes[4*g+t][8:] = c
    return b''.join(struct.pack('<12I', *row) for row in lanes)


def first(x, y):
    for pos, ((a,), (b,)) in enumerate(zip(struct.iter_unpack('<I', x), struct.iter_unpack('<I', y))):
        if a != b:
            return dict(row=COORD[pos][0], col=COORD[pos][1], byte=4*pos,
                        left='%08x' % a, right='%08x' % b)
    return None


# Digests of the hand-derived 13-frame tables in rule order.
BANK = {
    'hi.direct.edge': '7a24fb9ff47ba7fa9feebd0cc359dc4fadf9754b29202a654d1d22b558013bdc',
    'hi.direct.split': '9f4739fd14fe0a573925256e22eaeb40b2b9779c0765397f170fe6ea37a77cc0',
    'hi.swapped.edge': '13bb512490f2429e8dca11d3b8fa261b5bf1a4c399c612ea81eed8cd268117c0',
    'hi.swapped.split': '15c9cf67554c8c358d470dbdcffb45a67a98b1f6d4fa7506e166dba14cb62211',
    'lo.direct.edge': '9d033444655a560ad2b570d55f88cc45e3f399cdd9608167f155d86e2916095f',
    'lo.direct.split': '07d099f23fee8d2e0f3e9570a2fcb0e08d87d3957fdc02b84e5dedcc4887cc73',
    'lo.swapped.edge': 'b1157a3efb6648ddf7214c9f4c03d6b647b7df9a8031da160f14ec2108aa3a46',
    'lo.swapped.split': '0aa74babdf3da53cb988264afc660d1f9d001f7caa663f31ceaa81b63075153f',
}


def suite():
    data, gold = {}, {}
    for key, (entry, case) in KEYS.items():
        side, selector = entry[3:], SELECT[entry]
        if case == 'dense':
            packet, baseline = check.dense(selector)
            image = packet[4:]
        elif case == 'marker':
            image = check.packet(selector, check.marker(selector))[4:]
            baseline = check.answer()
        elif case.startswith('joint'):
            image = joint_cases.packet(lambda tag: data[side+'.'+tag], int(case[-1]))
            require(sha(image) == joint_cases.PINS[key], 'joint input')
        else:
            image = arithmetic(side, case)
            require(sha(image) == PINS[key], 'frozen input '+key)
        data[key], gold[key] = image, {}
        for order in ORDERS:
            actual = predict(image, selector, order)
            if case in ('dense', 'marker'):
                require(len(set(actual)) == 1, 'inexact layout')
                if order == 'direct':
                    require(actual[0] == baseline, 'logical layout')
            elif case in ('split','edge'):
                require(sha(b''.join(actual)) == BANK[side+'.'+order+'.'+case], 'arithmetic table')
            for rule, x in zip(RULES, actual):
                gold[key][order+'.'+rule] = x
        if case.startswith('joint'):
            joint_cases.projection(gold, lambda tag: side+'.'+tag, int(case[-1]), COORD, require)
        require(set(gold[key]) == set(LABELS), 'coverage')
    require(len(set(data.values())) == 12, 'input collision')
    for s in ('lo', 'hi'):
        split, edge = (gold[s+'.'+case] for case in ('split', 'edge'))
        require(len(set(split.values())) == 14 and len(set(edge.values())) == 18, 'projection')
        require(len({(split[l], edge[l]) for l in LABELS}) == 26, 'combined collision')
    return data, gold


def with_groups(frozen):
    # Keep the original thirteen-rule decision tree and its pins intact.
    data, original = frozen
    gold = {key: dict(values) for key, values in original.items()}
    for key, (entry, _) in KEYS.items():
        for order in ORDERS:
            result, = predict(data[key], SELECT[entry], order, grouped=True)
            gold[key][order+'.grouped'] = result
    return data, gold


def classify(suite_data, records):
    """One tuple (exact input, symbol, 512-byte output) per new key, with no pooling."""
    data, gold = suite_data
    if type(records) is not dict or set(records) - set(KEYS):
        return 'invalid', 'key set'
    candidates = set(next(iter(gold.values())))
    mixed = []
    for key, row in records.items():
        if type(row) is not tuple or len(row) != 3:
            return 'invalid', key
        raw, entry, result = row
        if type(raw) is not bytes or raw != data[key] or type(result) is not bytes or len(result) != 512:
            return 'invalid', key
        if entry != KEYS[key][0]:
            return 'wrong_selector', key
        if any((v & 0x7f800000) == 0x7f800000 for (v,) in struct.iter_unpack('<I', result)):
            return 'invalid', key
        matches = {l for l, y in gold[key].items() if y == result}
        if not matches:
            for n in range(0, 512, 4):
                if all(y[n:n+4] != result[n:n+4] for y in gold[key].values()):
                    return 'unknown', (key, COORD[n//4], n, result[n:n+4].hex())
            mixed.append(key)
        candidates &= matches
    if mixed:
        return 'mixed', mixed
    if not candidates:
        return 'conflicting', None
    if set(records) != set(KEYS) or len(candidates) != 1:
        return 'inconclusive', sorted(candidates)
    return 'matched', candidates.pop()


def witnesses(gold):
    # Split and edge precede the layout and joint controls.
    for left, right in itertools.combinations(LABELS, 2):
        for key in KEYS:
            difference = first(gold[key][left], gold[key][right])
            if difference:
                yield dict(left_label=left, right_label=right, key=key, **difference)
                break
        else:
            raise ValueError(('unresolved', left, right))


def audit_first(gold):
    # Hand-derived decision tree. Compare against exhaustive lane-order byte scans.
    codes = dict(zip(RULES, ('0401', '4411', '3311', '2210', '0400', '3310', '3310',
                             '4411', '4411', '4411', '2211', '2210', '2210')))
    count = 0
    for hit in witnesses(gold):
        a, b = hit['left_label'], hit['right_label']
        oa, ra = a.split('.')
        ob, rb = b.split('.')
        case = 'split'
        offset = next((p for p, x, y in zip((0, 8, 192, 200), codes[ra], codes[rb]) if x != y), None)
        if offset is None:
            if oa != ob:
                offset = 256
            else:
                case = 'edge'
                offset = 64*next(i for i, outlier in enumerate(
                    ('ceil', 'hstep', 'hmix', 'normT', 'zeroT', 'exactZ')) if outlier in (ra, rb))
        require(hit['key'] == 'lo.'+case and hit['byte'] == offset, hit)
        for side in ('lo', 'hi'):
            frames = gold[side+'.'+case]
            require(first(frames[a], frames[b])['byte'] == offset, (a, b, side))
        count += 1
    require(count == 325, 'first differences')


def controls(frozen):
    data, gold = frozen

    def fake(label):
        return {key: (data[key], entry, gold[key][label]) for key, (entry, _) in KEYS.items()}

    for label in LABELS:
        require(classify(frozen, fake(label)) == ('matched', label), label)
    audit_first(gold)
    joint_cases.check_transitions(frozen, LABELS, classify, require)
    base = fake('direct.halves')
    split, edge, dense, marker = list(KEYS)[:4]
    image, symbol, raw = base[split]

    def reject(expected, records):
        got = classify(frozen, records)
        require(got[0] == expected, (expected, got))

    def replace(key, output):
        return {**base, key: (*base[key][:2], output)}

    reject('inconclusive', {})
    reject('inconclusive', {k: v for k, v in base.items() if k != dense})
    reject('inconclusive', {k: v for k, v in base.items() if k.startswith('lo.')})
    reject('invalid', {**base, 'mx_lo.pair': base[split]})
    reject('invalid', {**base, split: (data[dense], symbol, raw)})
    reject('invalid', {**base, split: (image, symbol, raw[:-1])})
    reject('invalid', replace(split, struct.pack('<I', 0x7fc00000)+raw[4:]))
    reject('wrong_selector', {**base, split: (image, 'mx_hi', raw)})
    reject('unknown', replace(split, struct.pack('<I', 0x3f800100)+raw[4:]))
    reject('mixed', replace(split, gold[split]['direct.serial'][:4]+raw[4:]))
    reject('conflicting', replace(edge, gold[edge]['direct.hstep']))
    reject('conflicting', replace(split, gold[split]['swapped.halves']))
    changed = fake('direct.single')
    reject('conflicting', {k: base[k] if k.startswith('lo.') else changed[k] for k in KEYS})
    for key in (dense, marker):
        y = base[key][2]
        reject('unknown', replace(key, bytes([y[0] ^ 1])+y[1:]))
    for side in ('lo', 'hi'):
        key = side+'.split'
        ba, ta, bb, tb = SELECT['mx_'+side]
        # All incorrect legal byte/thread choices collapse to three poison patterns.
        for wrong in ((ba ^ 2, ta, bb, tb), (ba, ta, bb ^ 2, tb), (ba ^ 2, ta, bb ^ 2, tb)):
            for order in ORDERS:
                for output in predict(data[key], wrong, order):
                    require(output not in gold[key].values(), 'selector collision')
                    require(classify(frozen, replace(key, output))[0] in ('mixed', 'unknown'), 'bad selection')
    for side in ('lo','hi'):
        for tag in ('dense','marker'):
            key = side+'.'+tag
            altered = bytearray(data[key])
            # Move K=0 to K=1 in A, or permute both operands together.
            for offset in range(0, 1536, 48):
                for n in range(offset, offset+(24 if tag == 'dense' else 1)):
                    v = altered[n]
                    altered[n] = (v >> 4) | ((v & 15) << 4)
                if tag == 'marker':
                    break
            require(altered != data[key], 'layout control')
            for order in ORDERS:
                for output in predict(bytes(altered), SELECT['mx_'+side], order):
                    original = gold[key][order+'.single']
                    changes = sum(x != y for x,y in zip(struct.iter_unpack('<I', original),
                                                        struct.iter_unpack('<I', output)))
                    require(changes == (8 if tag == 'marker' else 0), 'K permutation')
            reject('invalid', {**base, key: (bytes(altered), 'mx_'+side, base[key][2])})
    print('26 signatures, 325 first differences, 156 wrong selector cases and 4 layout mutations')


def main(exe):
    frozen = suite()
    controls(frozen)
    frozen = with_groups(frozen)
    data, gold = frozen
    for label in next(iter(gold.values())):
        records = {k: (data[k], entry, gold[k][label]) for k,(entry,_) in KEYS.items()}
        require(classify(frozen, records) == ('matched', label), label)
    payload = b''.join(struct.pack('<I', check.SELECT.index(SELECT[entry])) + data[key]
                       for key,(entry,_) in KEYS.items())
    # Frozen GB10 words in lane/register order, after stripping the echoed inputs.
    require(sha(payload) == '2818f44b9fd8efc3c5653c1b550bf5733259d165abfa3fa765ea1423055c23ba', 'capture inputs')
    measured = '4465abde453062f94bbc9f32f16adf4280e7b85b65d9954d9b1a698ad8cc4918'
    for mode, label in ((0, 'direct.halves'), (1, 'direct.serial'), ('grouped', 'direct.grouped')):
        child = check.run(exe, mode, payload)
        require(not child.returncode and not child.stderr and len(child.stdout) == 512*len(KEYS),
                (child.returncode, child.stderr, len(child.stdout)))
        records = {}
        for i, (key,(entry,_)) in enumerate(KEYS.items()):
            result = child.stdout[512*i:512*(i+1)]
            records[key] = data[key], entry, result
            require(result == gold[key][label], (key, label, first(result, gold[key][label])))
        require(classify(frozen, records) == ('matched',label), 'wrong rule')
        if mode == 'grouped':
            require(sha(child.stdout) == measured, 'GB10 result digest')
        print(mode, label, '12 warps, 1536 words matched')


if __name__ == '__main__':
    main(sys.argv[1])

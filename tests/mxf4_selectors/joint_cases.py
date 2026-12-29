# SPDX-License-Identifier: Apache-2.0
"""Keep A and both scale suppliers in the same quad. Select B by column."""
import itertools
import struct

SOURCES = [('split', 0), ('split', 3), ('edge', 1), ('edge', 2),
           ('edge', 3), ('edge', 4), ('edge', 5), ('edge', 7)]
PINS = {
    'lo.joint0': '6c23e9ff0cb51503c5e06dc095225c2ad79f710a77af6fac92fd513198e9f0d0',
    'lo.joint1': 'b493a27e86bf283bff6564c89ec39f76c77d508edbdd256199fa90157c42a84e',
    'hi.joint0': 'ae9b0beb557b2033a6ac5a41a54f573d3f6d0e343151b682d5f68d74ecd59e54',
    'hi.joint1': '324edbd731ae6d752dba347db47481738ceed26c04dc847633cad58e01d99d59',
}


def packet(source, rev):
    lanes = {tag: list(struct.iter_unpack('<12I', source(tag))) for tag in ('split','edge')}
    result = bytearray()
    for g, (tag, q) in enumerate(SOURCES[::-1] if rev else SOURCES):
        b = 'split' if g % 2 == rev else 'edge'
        for t in range(4):
            ar = lanes[tag][4*q+t]
            br = lanes[b][4*g+t]
            result.extend(struct.pack('<12I', *ar[:4], *br[4:6], ar[6], br[7], *ar[8:]))
    return bytes(result)


def projection(gold, key, rev, coords, require):
    signatures = set()
    for label, frame in gold[key('joint'+str(rev))].items():
        selected = bytearray()
        for pos, (row, col) in enumerate(coords):
            tag, src = SOURCES[7-row%8 if rev else row%8]
            if (tag == 'split') != (col%2 == rev):
                continue
            offset = 4*coords.index((src+8*(row//8), col))
            word = gold[key(tag)][label][offset:offset+4]
            require(frame[4*pos:4*pos+4] == word, (label, row, col))
            selected.extend(word)
        require(len(selected) == 256, '64 inherited positions')
        signatures.add(bytes(selected))
    require(len(signatures) == 26, 'inherited signature collision')
    distances = [sum(a != b for a,b in zip(struct.iter_unpack('<I', x), struct.iter_unpack('<I', y)))
                 for x,y in itertools.combinations(gold[key('joint'+str(rev))].values(), 2)]
    require(min(distances) == 8, 'minimum frame distance')


def check_transitions(frozen, labels, classify, require):
    data, gold = frozen
    for side in ('lo','hi'):
        def key(case):
            return side+'.'+case
        one, two = key('joint0'), key('joint1')
        for left, right in itertools.product(labels, repeat=2):
            # Supplying just the two packets must be enough to find a conflict.
            pair = {k: (data[k], 'mx_'+side, gold[k][label])
                    for k,label in ((one,left),(two,right))}
            status, details = classify(frozen, pair)
            if left == right:
                require((status, details) == ('inconclusive', [left]), 'missing layout acceptance')
            else:
                require(status == 'conflicting', (side,left,right,status))
        for order in ('direct','swapped'):
            names = [name for name in labels if name.startswith(order+'.')]
            pairs = {(gold[key('split')][l],gold[key('edge')][l]) for l in labels}
            count = sum((gold[key('split')][a],gold[key('edge')][b]) in pairs
                        for a,b in itertools.permutations(names,2))
            require(count == 42, 'old mixed-rule alias count')
        print(side, '650 conflicts, 26 partial records, 156/156 rule changes per order')

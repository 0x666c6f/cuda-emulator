# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: source_location.cu's 5 places against the lines of the source marked PLACE and gb10.txt.
Each line is that of its mark (the call of here() for the default argument), the column is 0 as libcu++ gives it to nvcc, the file is
source_location.cu, and the default-constructed place has line 0 and empty names."""
import hashlib, pathlib, struct, sys
HERE = pathlib.Path(__file__).resolve().parent


def fnv(b):
    h = 0xCBF29CE484222325
    for c in b: h = ((h ^ c) * 0x100000001B3) & ((1 << 64) - 1)
    return h


def marks():
    return {l.split('// PLACE ')[1].strip(): i for i, l in enumerate((HERE / 'source_location.cu').read_text().splitlines(), 1) if '// PLACE ' in l}


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 160, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1:] if g.exists() else None
    w = struct.unpack('<20Q', data); m = marks(); f = fnv(b'source_location.cu'); bad = []
    for k, (name, line) in enumerate((('current', m['current']), ('call', m['call']), ('callee', m['callee']))):
        if w[4 * k] != line or w[4 * k + 1] != 0 or w[4 * k + 3] != f: bad.append(name)
    if w[12:16] != (0, 0, fnv(b''), fnv(b'')): bad.append('default')
    if w[16:20] != (m['macro'], 0, 0, f): bad.append('__LINE__/__FILE__')
    if len({w[2], w[6]}) != 1 or w[2] == w[10]: bad.append('function names')  # current() and here() in the kernel, callee apart
    digest = hashlib.sha256(data).hexdigest()
    if bad: print('not as the source says:', bad, [w[4 * k] for k in range(5)])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 20 answers of 8 bytes\n{digest}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'5 places: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as the source says'); sys.exit(bool(miss or bad))

# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: cuda_type_traits.cu's traits against gb10.txt. The kernel and the host give the same words, and
the facts of CUDA's vector types are as their definition: float4 has 4 floats, int2 2 ints, uchar3 3 bytes, double2 2 doubles, longlong4 4
long longs; no other type of the list is a vector type; vector_type_t names float4, int2, uchar3 and double1; CUDA has float4, double3 and longlong4,
and no char16 and no vector of a struct."""
import hashlib, pathlib, struct, sys
VECTORS = {5: (4, 4), 6: (2, 4), 7: (3, 1), 8: (2, 8), 9: (4, 8)}  # word: (vector_size_v, sizeof of the scalar)
FLOATS = {0, 1}  # float and double are floating-point types; the vector types of them are not


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(bytes(8)); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == 36 * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-1:] if g.exists() else None
    w = struct.unpack('<36Q', data); k, h = w[:18], w[18:]; bad = []
    if k != h: bad.append(f'kernel and host differ in words {[i for i in range(18) if k[i] != h[i]]}')
    for i in range(16):
        vs, ss = VECTORS.get(i, (0, 0))
        if (k[i] >> 8 & 0xFF, k[i] >> 16 & 0xFF, k[i] >> 3 & 1, k[i] & 1) != (vs, ss, int(vs > 0), int(i in FLOATS)): bad.append(f'type {i}')
    if k[16] != 0b1111: bad.append('vector_type_t')
    if k[17] != 0b10011: bad.append('has_vector_type_v')
    digest = hashlib.sha256(data).hexdigest()
    if bad: print('not as <cuda/type_traits> says:', bad, [hex(v) for v in k])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 36 answers of 8 bytes\n{digest}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'18 traits: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as <cuda/type_traits> says'); sys.exit(bool(miss or bad))

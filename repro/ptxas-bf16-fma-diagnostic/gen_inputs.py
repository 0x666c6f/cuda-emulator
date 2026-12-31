"""Write in1.bin: 3 x 1024 little-endian 32-bit words a, b, c from xorshift32 (seed 0x2b16fa11, draws interleaved a b c).
Synthetic data only. Scalar kernels read thread i's operand as the 16-bit word at byte 2*i of each array."""
import struct, sys
s, out = 0x2b16fa11, ([], [], [])
for _ in range(1024):
    for v in out:
        s ^= (s << 13) & 0xffffffff; s ^= s >> 17; s ^= (s << 5) & 0xffffffff
        v.append(s)
open(sys.argv[1] if len(sys.argv) > 1 else 'in1.bin', 'wb').write(struct.pack('<3072I', *out[0], *out[1], *out[2]))

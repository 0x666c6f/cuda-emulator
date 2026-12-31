"""inputs.py FILE: 4,096 pairs of 32-bit words: every pair of 64 edge words (limits of 8, 16 and 32 bits, signed and not, and their neighbours)."""
import struct, sys
E = sorted({x & 0xFFFFFFFF for b in (8, 16, 32) for v in (0, 1, (1 << b - 1) - 1, 1 << b - 1, (1 << b) - 1, -(1 << b - 1), -1, -2) for x in (v, v + 1, v - 1)} | {0x12345678, 0x7F7F7F7F, 0x80808080, 0xFEFEFEFE})
E = (E * 2)[:64]
open(sys.argv[1], 'wb').write(b''.join(struct.pack('<II', a, b) for a in E for b in E))

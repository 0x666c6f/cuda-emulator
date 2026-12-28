# The FP32 to E4M3 conversion

`cvt.rn.satfinite.e4m3x2.f32` is the first instruction of a kernel that packs FP8 operands. This test has it on the CPU.
The conversion is in this folder and not in `emu/`: the core does not have the instruction.

```sh
python3 -IB tests/e4m3_pack/check.py
```

It needs Linux, GNU C++17 and Python 3.8 or later.
With `-DCUDA_EMULATOR_FIXTURES=ON`, CTest runs this script as `e4m3_pack`.
The script compiles its own checks with `g++ -O2` in both Debug and Release builds.

By [PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), `cvt.rn.satfinite.e4m3x2.f32 d, a, b`
rounds to nearest even and takes magnitudes above 448 to 448 with the sign. It keeps subnormals and puts `b` in the low byte.
A NaN gives a NaN, but 0x7F and 0xFF are both NaNs and the text does not choose, so a NaN stops here.

| Check | Expected |
| --- | --- |
| Every FP32 value but the NaNs, 2 x 2,139,095,041 | The code that exact fractions give |
| 254 x 254 pairs of codes | The first argument in the low byte |
| 2,050 packed cases | 2,048 boundary cases and two reversed pairs agree with an exact scalar search |
| 6 NaNs in either place | SIGABRT and the message |
| Ties away from zero | At 2^-10 the low byte is 0x01 instead of 0x00. The full scan also rejects it. |
| Reserving exponent 15 | At 256 the low byte saturates to 0x77 (240) instead of 0x78 (256). |

The scalar check searches all 127 finite magnitudes, breaking ties by the low bit of the code.
It tests every exact code, all 126 midpoints and the FP32 neighbours on both sides, the neighbours
of 448, the smallest and largest FP32 subnormals, the smallest normal, the largest finite value
and infinity. For the 2,048 boundary cases, the other input is one FP32 step above 1.0.
The final two cases pack 35/32 and −33/16 in both orders. The first magnitude rounds up
and the second rounds down, so the two bytes need different rounding decisions.
Each scan reports its count and the last input it converted. The two scans must end at
positive infinity (0x7F800000) and negative infinity (0xFF800000), in that order.
The two faults run in separate temporary copies and must give their exact first mismatch.

Nothing here shows what a GPU computes.

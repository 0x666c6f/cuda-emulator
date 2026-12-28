# The FP32 to E4M3 conversion

`cvt.rn.satfinite.e4m3x2.f32` is the first instruction of a kernel that packs FP8 operands. This test has it on the CPU.
The conversion is in this folder and not in `emu/`: the core does not have the instruction.

```sh
python3 -IB tests/e4m3_pack/check.py
```

It needs Linux, GNU C++17 and Python 3.8 or later, and is not in CTest.

By [PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), `cvt.rn.satfinite.e4m3x2.f32 d, a, b`
rounds to nearest even and takes magnitudes above 448 to 448 with the sign. It keeps subnormals and puts `b` in the low byte.
A NaN gives a NaN, but 0x7F and 0xFF are both NaNs and the text does not choose, so a NaN stops here.

| Check | Expected |
| --- | --- |
| Every FP32 value but the NaNs, 2 x 2,139,095,041 | The code that exact fractions give |
| 254 x 254 pairs of codes | The first argument in the low byte |
| 6 NaNs in either place | SIGABRT and the message |
| The seeded mutant: ties away from zero | The scan fails at 0x3A800000, 2^-10 |

Nothing here shows what a GPU computes.

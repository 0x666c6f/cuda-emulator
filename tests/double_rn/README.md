# Finite double addition and multiplication

Define `SPARKPLUG_EMU_ENABLE_DOUBLE_RN` before including `cuda_builtins.h`.
This enables `__dadd_rn(double, double)` and `__dmul_rn(double, double)` for that
translation unit, outside API 1. Both operands must be finite IEEE binary64.
NaNs and infinities stop the process, including infinity produced by a previous
overflow. The primitives model result bits only. They neither emulate exception
flags nor correct the caller's evaluation of operand expressions.

For the sampled draft path, Sparkplug `daa208b9` routes a draft-tagged K13
screen to L1 in `k13_head.cu:38-40`. With a draw request and nonzero draft
index, `l1_draft_screen.cu:627-630` launches `k_pick_draw`. When weights are
kept, lines 483-491 sum the promoted weights in order, multiply the random
variate by the total, and accumulate for comparison. Each step rounds
separately. The main Q2 screen has no such call. This test does not run
either kernel or supply the subtraction and other operations in `exp64`.

The implementation uses unsigned 128-bit integers. Two 53-bit mantissas
multiply exactly in 106 bits. An add aligns by at most 54 places, so it
needs at most 107 bits. For a larger gap the smaller operand is strictly
below one quarter of a unit in the larger significand, even accounting for
the shorter step below a power of two. Packing rounds once to nearest, ties
to even, with gradual underflow, signed zero and signed infinity on overflow.

Run from the root with GNU C++17 and Python 3.

```sh
python3 -IB tests/double_rn/verify.py
cmake -S . -B build-double -DCMAKE_BUILD_TYPE=Release
cmake --build build-double --target double_rn --parallel 1
ctest --test-dir build-double -R '^(reject_)?double_rn_' --output-on-failure --no-tests=error
```

The Python check converts exact rational results to binary64 once. It checks
4,897 words, including both operations on 400 signed boundary pairs,
and a seeded halfway sum that must reject a private ties-away mutation by
one bit. The C++ checks compare literal words in four rounding modes, test
a multiply/add that would differ if fused, run 64 lanes and require aborts
for nonfinite inputs. All checks are CPU-only.

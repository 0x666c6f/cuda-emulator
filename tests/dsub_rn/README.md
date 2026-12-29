# Independent binary64 subtraction

Define `CUDA_EMU_ENABLE_DSUB_RN` before including `cuda_builtins.h`.
No add or multiply helper is required. This spelling is outside API 1.

The [CUDA double intrinsic reference](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html)
specifies nearest-even subtraction without contraction. Finite cancellation
gives positive zero, including equal signed zeros. Only negative zero minus
positive zero gives negative zero. A single infinite operand determines
the result sign after negating the subtrahend. Opposite infinities give the
sign of the first operand. CUDA leaves the bits of a NaN open. Here they
are those of a GB10, which `tests/rounding` holds: a NaN operand made
quiet, of two the second, and fff8000000000000 for equal infinities. The result
contract excludes exception flags and evaluation of operand expressions.

For finite magnitudes the larger significand shifts by at most 54 places
before the exact integer sum or difference. A larger gap puts the smaller
operand strictly below the halfway point even on the short side of a power
of two. The 107-bit intermediate fits in an unsigned 128-bit integer.
Cancellation normalizes down to subnormal spacing. Only discarded bits
affect the final nearest-even rounding.

A range reduction such as that of an exponential subtracts the high and the low
product of `k` and ln 2 in this order. The test supplies both products for one `k`
as literals and checks both intermediate words.

Run with GNU C++17 and Python 3 from the repository root.

```sh
python3 -IB tests/dsub_rn/verify.py
cmake -S . -B build-dsub -DCMAKE_BUILD_TYPE=Release
cmake --build build-dsub --target dsub_rn --parallel 1
ctest --test-dir build-dsub -R '^dsub_rn_' --output-on-failure --no-tests=error
```

The Python check tests opt-in isolation and compares 3,473 finite pairs
against exact rational differences rounded once. Seed `0xd5b62` makes
the first case sensitive to dropping a term exactly 54 places below one.
The private mutation must return one instead of the preceding binary64
word. CTest covers 38 literal triples, the two reduction steps, four host
rounding modes and a 64-lane CPU launch.

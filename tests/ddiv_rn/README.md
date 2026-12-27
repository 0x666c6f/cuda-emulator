# Binary64 division

Define `SPARKPLUG_EMU_ENABLE_DDIV_RN` before the first include of
`cuda_builtins.h`. The switch is independent of `SPARKPLUG_EMU_ENABLE_DOUBLE_RN`.
The [CUDA division contract](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html)
specifies nearest-even rounding and the XOR sign for non-NaN results.
The emulator uses a positive quiet NaN with all fraction bits set for NaN
inputs, zero over zero and infinity over infinity. Tests check the quiet NaN
class. No device payload, exception flags or caller expression evaluation
are modeled.

The helper normalizes both finite nonzero operands and divides integers at
the final binary64 spacing. Comparing twice the exact remainder with the
divisor resolves rounding in one step, even for subnormals.

At Sparkplug `6221cc9f` and `daa208b9`, `k14_sample.cu:565–569` selects
the coupled sampler with both sample and coupled flags and candidate IDs.
A matching record with positive count reaches `coupled_row` at line 525.
After a usable ranking, a matching zero weight and all-zero record produce
`0/0` at line 435 **before** the positivity test at line 439 selects the
plain draw. A missing token instead gives a negative sentinel and skips
division. Lines 444, 448, 463, 464 and 479 use division for the target,
acceptance test and residual distribution.

Run these CPU checks from the repository root.

```sh
python3 -IB tests/ddiv_rn/verify.py
cmake -S . -B build-div -DCMAKE_BUILD_TYPE=Release
cmake --build build-div --target ddiv_rn --parallel 1
ctest --test-dir build-div -R '^ddiv_rn_edges$' --no-tests=error --output-on-failure
```

The C++ fixture checks fixed words under four host rounding modes. Python
checks signed boundaries, seeded random words and underflow ties with
exact rational arithmetic, plus switch isolation and four faulty variants.
These checks cover the primitive only. They do not execute K14.

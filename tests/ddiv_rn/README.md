# Binary64 division

Define `CUDA_EMU_ENABLE_DDIV_RN` before the first include of
`cuda_builtins.h`. The switch is independent of `CUDA_EMU_ENABLE_DOUBLE_RN`.
The [CUDA division contract](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html)
specifies nearest-even rounding and the XOR sign for non-NaN results.
The bits of a NaN, which CUDA leaves open, are those of a GB10, held by
`tests/rounding`: a NaN operand made quiet, of two the first, and
fff8000000000000 for zero over zero and infinity over infinity. Exception
flags and caller expression evaluation are not modeled.

The helper normalizes both finite nonzero operands and divides integers at
the final binary64 spacing. Comparing twice the exact remainder with the
divisor resolves rounding in one step, even for subnormals.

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
These checks cover the primitive only.

# FP32 division

Including `cuda_emu.h` provides `__fdiv_rn(float, float)`. The implementation,
`emu::div_rn`, also works through a direct include of `fdiv_rn.h`. Callers
that pass FP32 bit patterns to the core library can use this C linkage declaration.

```cpp
extern "C" uint32_t emu_div(uint32_t a, uint32_t b);
```

Link only the library definition of `emu_div`. Remove any local placeholder
and its build input before linking. The adapter has no additional entry point.

The core divides integer significands, retains the remainder through underflow
and rounds once to nearest, breaking ties toward even. This matters for 5/3,
which rounds to `0x3fd55555`. Multiplying by the rounded reciprocal gives
`0x3fd55556`. Subnormal inputs and outputs are preserved. Zeros and infinities
take the XOR of the input signs. NaNs, zero divided by zero and infinity
divided by infinity return the emulator's canonical NaN, `0x7fffffff`.

These rules apply to the binary32 operands at entry. Compile caller code
with the package flags, including `-ffp-contract=off`. Earlier expressions
can depend on the host rounding mode and compiler options.

## Verification

The installed package includes `fdiv_rn.h`. The scalar CTest checks the
intrinsic and C function. The API test checks the C++ signatures.
For the extended check on little-endian Linux with GNU C++17 and Python 3, run

```sh
python3 -B tests/run_fdiv_rn_verify.py build/fdiv-rn-verify
```

The two builds exercise a C++ port of the three Sparkplug division tests,
including 260,100 signed pairs checked by exact products. They also cover
boundary cases, a 512 by 512 comparison against an FP64 reference, three
other rounding modes and a 64-thread launch. A separate program compares
both interfaces against 6,084 results generated with Python fractions.

Five fault controls cover reciprocal multiplication, flushing subnormals,
truncation, lost remainder bits and NaN payloads. A sixth checks compiler
rewriting of plain division only if the compiler probe observes it.
The report records a skip otherwise. The standalone checks leave the
Rust consumer suite and device comparison to their respective builds.

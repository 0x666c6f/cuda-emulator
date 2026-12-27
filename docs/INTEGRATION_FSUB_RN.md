# `emu/fsub_rn.h`: Exact-Once FP32 Round-to-Nearest-Even Subtraction

`emu/fsub_rn.h` provides the CPU functional implementation of CUDA `__fsub_rn(float, float)` (PTX `sub.rn.f32` without `.ftz`) for `sparkplug-cuda-emulator` (CMake compatibility target `sparkplug_cuda_sim`).

## Public Header and Symbols

Add `emu` to the compiler include path and include the header directly.

```cpp
#include "fsub_rn.h"
```

`emu/fsub_rn.h` depends only on `<stdint.h>` and `emu/arith.h`, and defines:

- `float emu::sub_rn(float a, float b)`: exact-once IEEE-754 binary32 round-to-nearest-even subtraction.
- `static inline float __fsub_rn(float a, float b)`: device-intrinsic wrapper forwarding to `emu::sub_rn(a, b)` (guarded by `SPARKPLUG_EMU_FSUB_RN_INTRINSIC_DEFINED`).

## Numerical Semantics

`emu::sub_rn` performs 64-bit integer significand alignment with 32 fractional and sticky bits to compute the difference.

1. **Rounding and subnormals:** Computes the exact real difference `a - b` and rounds once to IEEE-754 binary32 nearest-even, preserving subnormal operands and gradual underflow.
2. **Signed zeros and cancellation:** Returns `-0.0f` (`0x80000000u`) only for `(-0.0f) - (+0.0f)`. All other zero pairs and all equal finite cancellations `x - x` return `+0.0f` (`0x00000000u`).
3. **Infinities and NaNs:** Propagates infinities for `(±inf) - finite`, `finite - (±inf)`, and opposite-sign `(±inf) - (∓inf)`. Canonicalizes any quiet or signaling NaN operand, as well as equal-sign `(+inf) - (+inf)` and `(-inf) - (-inf)`, to `emu::kNan` (`0x7FFFFFFFu`), matching `emu/arith.h`.
4. **Operand rounding.** In `__fsub_rn(a * b, c)`, the caller computes the binary32 product first. Its value can depend on the caller's compiler options and floating-point environment. The helper subtracts the two supplied binary32 values using integer arithmetic, so its own rounding stays nearest-even regardless of the host rounding mode. The multiply and subtraction cannot fuse into one instruction.

## Standalone verification

From the repository root on little-endian Linux (x86-64 or AArch64) with GNU C++17 and Python 3, run

```sh
python3 tests/run_fsub_rn_verify.py build/fsub-rn-verify
```

The runner builds with contraction off and fast contraction enabled. It checks 33 named cases, 262,144 pairs against a binary64 reference, 6,084 pairs against exact rational arithmetic, three host rounding modes and a 64-lane launch. Five fault controls always run.

The sixth control (F4) uses an ordinary multiply and subtract that can fuse into one instruction. The runner probes the actual compiler and target. On x86-64 it tries `-mfma` when Linux reports FMA support, unless the flags already select or disable it. The baseline target remains available without FMA.

- A fused probe gives `0x33800000`. F4 must reproduce that value while the helper gives `0x00000000`.
- An unfused probe gives `0x00000000`. Both expressions must give zero. The report counts five controls and marks F4 as `SKIPPED_NO_HW_FMA`. This label describes the selected build, including builds with contraction disabled.
- A failed probe without a valid fallback or an unexpected result stops verification.

To exercise the unfused path on a machine with FMA, run

```sh
CXXFLAGS=-ffp-contract=off python3 tests/run_fsub_rn_verify.py build/fsub-rn-unfused
```

## Installation

The default CMake install places the header at `include/sparkplug-cuda-emulator/fsub_rn.h`. Include it directly alongside `cuda_emu.h`. Run the verification command separately from CTest.

# `emu/fsub_rn.h`: Exact-Once FP32 Round-to-Nearest-Even Subtraction

`emu/fsub_rn.h` provides the CPU functional implementation of CUDA `__fsub_rn(float, float)` (PTX `sub.rn.f32` without `.ftz`) for `sparkplug-cuda-emulator` (CMake compatibility target `sparkplug_cuda_sim`).

## Public Header and Symbols

Add `emu` to the compiler include path and include the header directly:

```cpp
#include "fsub_rn.h"
```

`emu/fsub_rn.h` depends only on `<stdint.h>` and `emu/arith.h`, and defines:

- `float emu::sub_rn(float a, float b)`: exact-once IEEE-754 binary32 round-to-nearest-even subtraction.
- `static inline float __fsub_rn(float a, float b)`: device-intrinsic wrapper forwarding to `emu::sub_rn(a, b)` (guarded by `SPARKPLUG_EMU_FSUB_RN_INTRINSIC_DEFINED`).

## Numerical Semantics and Assumptions

`emu::sub_rn` performs 64-bit integer significand alignment with 32 fractional and sticky bits rather than delegating to a host floating-point `a - b` or `a + (-b)` expression:

1. **Rounding and subnormals:** Computes the exact real difference `a - b` and rounds once to IEEE-754 binary32 nearest-even, preserving subnormal operands and gradual underflow.
2. **Signed zeros and cancellation:** Returns `-0.0f` (`0x80000000u`) only for `(-0.0f) - (+0.0f)`. All other zero pairs and all equal finite cancellations `x - x` return `+0.0f` (`0x00000000u`).
3. **Infinities and NaNs:** Propagates infinities for `(+-inf) - finite`, `finite - (+-inf)`, and opposite-sign `(+-inf) - (-+inf)`. Canonicalizes any quiet or signaling NaN operand, as well as equal-sign `(+inf) - (+inf)` and `(-inf) - (-inf)`, to `emu::kNan` (`0x7FFFFFFFu`), matching `emu/arith.h`.
4. **Subtraction boundary and caller assumptions:** `emu::sub_rn` protects only the subtraction step and call boundary for already-evaluated binary32 `float` operands (`a`, `b`). Because both inputs are bit-cast to `uint32_t` on entry, the subtraction step itself rounds to nearest-even regardless of host `fesetround` rounding modes or host FTZ/DAZ state, and cannot fuse with an adjacent multiply into a single FMA instruction. Caller expressions evaluated before `__fsub_rn` is entered (for example plain `a * b` in `__fsub_rn(a * b, c)` when not using `__fmul_rn(a, b)`) are computed by the caller first and can still follow host rounding modes (`fesetround`), host FTZ/DAZ state, and caller compiler options. Compilation assumes IEEE-754 binary32 `float`, `FLT_EVAL_METHOD == 0` (enforced by `static_assert` in `emu/arith.h`), and no `-ffast-math` (such as `-ffinite-math-only` or `-fno-signed-zeros`).

## Standalone Verification

From the repository root on little-endian Linux (x86-64 or AArch64) with a C++17 compiler (GNU C++ or Clang via `CXX`) and Python 3, run:

```sh
python3 tests/run_fsub_rn_verify.py build/fsub-rn-verify
```

The runner compiles `tests/fsub_rn_oracle.cpp` with `emu/cuda_emu.cpp` under `-O2 -ffp-contract=off` and `-O3 -ffp-contract=fast`. It unconditionally checks 33 named cases, 262,144 pairs against a binary64 reference, 6,084 pairs against exact rational (`fractions.Fraction`) arithmetic, three host dynamic rounding modes, a 64-lane fiber launch, `__fsub_rn(v * v, corr) == +0.0f` (`0x00000000`), and five bit-level fault controls (`F1`, `F2`, `F3`, `F5`, `F6`).

The sixth control (`F4`) evaluates `v * v - corr` in a single expression so both GCC and Clang can contract it into hardware FMA when supported. The runner probes the active compiler and target before building: on x86 targets it passes `-mfma` only when both the host CPU (`flags` contains `fma`) and compiler support it without warnings, unless `CXXFLAGS` already selects or disables `-mfma` / `-mno-fma`.

- When the probe contracts `v * v - c` (`0x33800000`), both C++ and Python enforce `mutant_f4_inline_bits == "33800000"` (`caught-target-FMA`) while `__fsub_rn(v * v, corr)` stays `"00000000"`.
- When the target or flags do not contract (`0x00000000`), only the `F4` contraction mutant expectation is gated off and recorded explicitly in both C++ (`obs_fast_contract.json`) and Python (`summary.json`, `run.log`) as `skipped-no-target-FMA`, while the uncontracted `__fsub_rn(v * v, corr) == +0.0f` assertion and all other checks remain unconditional.

To exercise the `skipped-no-target-FMA` path on a host with FMA, run:

```sh
CXXFLAGS=-ffp-contract=off python3 tests/run_fsub_rn_verify.py build/fsub-rn-unfused
```

## Installation and Deferred Integration

`cmake --install` places `emu/*.h` at `include/sparkplug-cuda-emulator/fsub_rn.h`, so consumers can include `"fsub_rn.h"` directly alongside `"cuda_emu.h"`. Re-exporting `"fsub_rn.h"` from `emu/cuda_emu.h` and registering `fsub_rn_oracle` in top-level `CMakeLists.txt` remain deferred to the separate header/CTest integration commit.

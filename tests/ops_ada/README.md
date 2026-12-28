# ops_ada

Opt-in header [emu/ops_ada.h](../../emu/ops_ada.h) (outside API 1) verified against
captures from `NVIDIA GeForce RTX 4060 Ti` (`sm_89`, driver `620.85.02`, CUDA `13.5`).
All helpers use pure integer / `unsigned __int128` arithmetic (no `<fenv.h>`) so results
are independent of the host rounding mode (`FE_TONEAREST`, `FE_TOWARDZERO`, `FE_UPWARD`,
`FE_DOWNWARD`). Default emulator headers (`arith.h`, `fdiv_rn.h`, `fsub_rn.h`,
`tensor_inputs.h`) are left untouched.

## APIs

| Group | Functions |
| --- | --- |
| FP8 / FP16 / BF16 conversions | `cvt_e4m3x2_rn_satfinite`, `cvt_e5m2x2_rn_satfinite`, `cvt_e4m3x2_rn_satfinite_f16x2`, `cvt_e5m2x2_rn_satfinite_f16x2`, `e4m3x2_to_f16x2`, `e5m2x2_to_f16x2`, `e4m3x2_to_bf16x2`, `e5m2x2_to_bf16x2`, `cvt_rn_f16x2_f32`, `cvt_rn_bf16x2_f32` |
| FP32 directed rounding | `fadd_{rn,rz,ru,rd}`, `fmul_{rn,rz,ru,rd}`, `fmaf_{rn,rz,ru,rd}`, `fdiv_{rn,rz,ru,rd}` |
| Scoped `sm_89` FP64 RN | `dadd_rn_sm89`, `dsub_rn_sm89`, `dmul_rn_sm89`, `ddiv_rn_sm89` |
| `half2` / `bf162` | `hadd2`, `hmul2`, `hfma2`, `hmax`, `hmin`, `hmax2`, `hmin2`, `bf162_add`, `bf162_mul`, `bf162_fma`, `bf16_max`, `bf16_min`, `bf162_max`, `bf162_min` |
| SFU (`MUFU`) | `ex2_approx_ftz`, `lg2_approx_ftz`, `rcp_approx_ftz`, `rsqrt_approx_ftz`, `sin_approx_ftz`, `cos_approx_ftz`, `tanh_approx` |

## Hardware rules measured on `sm_89`

### Canonical NaNs and NaN propagation
- `f32`/`f16x2` -> `e4m3x2`/`e5m2x2`: all NaNs (`qNaN`, `sNaN`, either sign, any payload) -> `0x7F`.
- `e4m3x2` (`0x7F`/`0xFF`) and `e5m2x2` (`0x7D`..`0x7F`/`0xFD`..`0xFF`) -> `f16x2`/`bf16x2` -> `0x7FFF`.
- `f32` -> `f16x2`/`bf16x2`, and `half2`/`bf162` ops (including both-NaN `hmax`/`hmin`) -> `0x7FFF`.
- All 16 FP32 rounding ops and all 7 SFU ops (including `lg2(neg)`, `rsqrt(neg)`, `sin/cos(+-Inf)`) -> `0x7FFFFFFF`.
- `d{add,sub,mul,div}_rn_sm89`: indeterminate (`0/0`, `Inf-Inf`, `0*Inf`, `Inf/Inf`) -> `0xFFF8000000000000`; when one or both inputs are NaN, operand `a` wins over `b` and sNaN is quieted with `| 0x0008000000000000` (sign and payload preserved). `dsub_rn_sm89` checks NaN before negating `b`, so `b`'s sign bit is not flipped (`0` diffs across all 484 rows).

### `ptxas 13.5` and precision findings
- `ptxas 13.5` on `sm_89` rejects all four direct BF16<->FP8 PTX conversions (`cvt.rn.bf16x2.e4m3x2`, `cvt.rn.bf16x2.e5m2x2`, `cvt.rn.satfinite.e4m3x2.bf16x2`, `cvt.rn.satfinite.e5m2x2.bf16x2`). `e4m3x2_to_bf16x2` and `e5m2x2_to_bf16x2` widen losslessly through `f16x2 -> f32 -> bf16x2`.
- `hfma2` and `bf162_fma` round once with no intermediate overflow via `f32_fma_odd_for_narrow` (round-to-odd in FP32 prevents double-rounding). Verified traps: `hfma2(0x2F10, 0x1C88, 0x3C00) = 0x3C01` (FP32 RN would give `0x3C00`), `bf162_fma(0x3E14, 0x40E0, 0xAB80) = 0x3F81` (FP32 RN would give `0x3F82`).
- `hmax`/`hmin`/`bf16_max`/`bf16_min` follow IEEE-754 `maxNum`/`minNum` (one NaN returns the non-NaN operand; `max(+0,-0)=+0`, `min(+0,-0)=-0`).
- `fadd_rd(+0, -0) = -0` (`0x80000000`); `fadd_rd(+0, +0) = +0`. `e4m3` saturates above `448` (`+-(464 + 1 ULP) -> 0xFE7E`, not `0x7F` NaN). `ddiv_rn_sm89(1.0, 2 - 2^-52) = 0x3FE0000000000001` tests the sticky remainder bit.
- `sin.approx.ftz` / `cos.approx.ftz` emit runtime `FMUL.RZ R, x, 0x3e22f983` (`1/(2*pi)`) before `MUFU.SIN`/`MUFU.COS` (preserving `-0` when `frac == 0` for negative inputs, e.g. `-1e9`, `-FLT_MAX`). Note that `ptxas 13.5` constant-folds compile-time literal `1e6` / `1e9` with exact range reduction (`sin(1e6)=0xBEB33259`, `sin(1e9)=0x3F0BBC65`), diverging from runtime hardware execution (`sin(1e6)=0xBEF15AE7`, `sin(1e9)=0x00000000`).
- `tanh.approx.f32` is non-FTZ: subnormals pass through unchanged and `tanh(+-Inf) = +-1.0`.

## Measured SFU error bounds (`sm89_sfu.txt`, 31 specials + 4,224 grid points)

| Op | Exact specials diff | Max ULP (vs `sm_89`) | Max abs error | Notes |
| --- | ---: | ---: | ---: | --- |
| `ex2_approx_ftz` | 0 | 2 | `1.19e-07` (`|y|<=1`) | FTZ in/out |
| `lg2_approx_ftz` | 0 | 36 | `1.91e-06` | `lg2(FLT_MAX)=0x42FFFFFF` (`-1 ULP`) |
| `rcp_approx_ftz` | 0 | 1 | `3.91e-03` (large `|y|`) | `rcp(-0)=-Inf` |
| `rsqrt_approx_ftz` | 0 | 1 | `1.53e-05` (large `|y|`) | `rsqrt(-0)=-Inf`, `rsqrt(neg)=0x7FFFFFFF` |
| `sin_approx_ftz` | 0 | — (near-zero) | `3.28e-07` (`|x|<=1000`, `FMUL.RZ`) | runtime `1e6`/`-1e6`/`1e9`/`-1e9`/`+-FLT_MAX` tested |
| `cos_approx_ftz` | 0 | 215 | `3.28e-07` (`|x|<=1000`, `FMUL.RZ`) | `cos(+-FLT_MAX)=1.0` |
| `tanh_approx` | 0 | 118 | `7.03e-06` | non-FTZ subnormal passthrough |

## Fixtures and limits

- `sm89_f16_to_fp8.txt`: exhaustive `65,536` `f16 -> e4m3` and `65,536` `f16 -> e5m2` (`lo == hi` + explicit `lo != hi`).
- `sm89_fp8_to_f16.txt`: exhaustive `256` `e4m3 -> f16` and `256` `e5m2 -> f16` (plus exact `bf16` widening).
- `sm89_f32_cvt.txt`: `737` cases across 4 host rounding modes (plus explicit BF16 normal/subnormal ties and `e4m3` sat `464 + 1 ULP`).
- `sm89_f32_rnd.txt`: `807` cases x 16 ops x 4 host rounding modes.
- `sm89_f64_rn.txt`: `484` cases x 4 ops x 4 host rounding modes (plus sticky-bit division trap).
- `sm89_h2_bf2.txt`: `576` `half2` + `576` `bf162` cases x 5 ops (plus FP32 double-round traps and scalar `hmax`/`hmin`).
- `sm89_sfu.txt`: `31` special rows + `4,224` finite grid rows x 7 ops (all `4,224` grid rows checked, including `|x| > 1000`).
- `sm89_t_{f32_cvt,f32_rnd,f64,h2b2,sfu}.txt`: sanitized `sm_89` torture suite (`1,720` FP32 conv, `330 x 16` FP32 rounding, `325 x 4` FP64, `850 x 5` distinct `lo != hi` `half2`/`bf162` + scalar `hmax`/`hmin`, `43 x 7` SFU boundaries including `ex2(-126/-126-2ulp/128)`, `sin(+-2^-126/+-1e7/+-1e9/+-FLT_MAX)`, `tanh(+-2^-126/+-9)`), run across all 8 host FP environments (`4 fesetround() x 2 FTZ/DAZ` on x86; `4 fesetround()` elsewhere). All 7 SFU outputs round through pure-integer `f64_to_f32_rn` and `sin`/`cos` apply `ftz_f32` to the `FMUL.RZ` product so host rounding mode and FTZ/DAZ cannot leak into results.
- `check_exhaustive.py` (`CUDA_EMULATOR_FIXTURES=ON`, `-O2`): checks all `4,294,967,296` (`2^32`) FP32 bit patterns across `e4m3` (vs `tests/e4m3_pack` + `0x7F` on all `16,777,214` NaNs), `e5m2`, `f16`, and `bf16`, all `65,536` `E4M3` pairs against `emu::tensor_inputs` (`64,516` finite + `1,020` NaN), and all `65,536` inputs for scalar `hmax`/`hmin`/`bf16_max`/`bf16_min`.

All captures are `sm_89`-specific (`RTX 4060 Ti`, CUDA `13.5`). Other GPU architectures (`sm_80`, `sm_86`, `sm_90a`, `sm_121a`) may differ in NaN propagation, `MUFU` polynomial bits, or `ptxas` lowering.

# Relocated Scalar UE5M3 Free-Conversion Rounding, Saturation, and Special-Value Boundaries

Verifies all six scalar UE5M3 free conversion functions in `cuda_fp8.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_ue5m3`
- `__nv_cvt_double_to_ue5m3`
- `__nv_cvt_halfraw_to_ue5m3`
- `__nv_cvt_bfloat16raw_to_ue5m3`
- `__nv_cvt_ue5m3_to_halfraw`
- `__nv_cvt_ue5m3_to_bf16raw`

Tests both saturation modes (`__NV_NOSAT`, `__NV_SATFINITE`) and all four
`cudaRoundMode` values across zero/subnormal lower boundaries (`2^-18`,
`2^-17`, `2^-14`), normal midpoints (`1.0`, `1.0625`), FP16-overflowing UE5M3
codes (`65536.0` = code `248`), MAXNORM/overflow boundaries (`114688.0`,
`122880.0`, `131072.0`), infinities, signed qNaN/sNaN payloads, and exhaustive
widening over all 256 UE5M3 codes (`248..254 -> 0x7C00` in `halfraw` while
remaining exact finite in `bf16raw`, `255 -> 0x7FFF`).

**Evidence distinction**: `golden.json` records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) `cuda_fp8.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware
captures (such as `tests/fp8_ue5m3_scalar/gb10.json`).

Three negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that wrong overflow rounding mode, wrong infinity saturation mode, and wrong
`halfraw` overflow threshold (`248 -> 250`) are each detected.

The same relocated CTest also builds `fallback.cu` against the installed
header. The GB10 capture in `fallback-gb10.hex` has 96 bytes per raw rounding
code, in order `0, 1, 2, 3, 4, 7, 0x80000000, 0xffffffff`. It covers a halfway
input, a value above halfway, and overflow across float, double, half, and
BF16 scalar and packed inputs with both saturation modes. The capture uses
CUDA 13.5.79 on GB10 (`nvcc -std=c++17 -arch=sm_121a`), and the CUDA 13.5.1
host output matches it exactly.

All four unrecognized encodings take the nearest-even path. The injected
round-toward-zero fallback changes these rows while leaving the four
recognized-mode rows exact.

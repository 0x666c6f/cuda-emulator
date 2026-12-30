# Relocated Scalar E8M0 Free-Conversion Rounding, Saturation, and Special-Value Boundaries

Verifies all four scalar E8M0 free conversion functions in `cuda_fp8.h` from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float_to_e8m0`
- `__nv_cvt_double_to_e8m0`
- `__nv_cvt_bfloat16raw_to_e8m0`
- `__nv_cvt_e8m0_to_bf16raw`

Tests both saturation modes (`__NV_NOSAT`, `__NV_SATFINITE`) and all four
`cudaRoundMode` values across lower subnormal/midpoint boundaries (`±0.0`,
`2^-127`, `3*2^-128`, `2^-126`), normal midpoint boundaries (`1.0`, `1.5`,
`2.0`), upper saturation boundaries (`2^127`, `1.5*2^127`, `2^128`),
infinities, signed qNaN/sNaN payloads, and exhaustive widening over all 256
E8M0 codes (`0x00 -> 0x0040`, `0xFF -> 0x7FFF`), comparing word-for-word
against CUDA 13.5.1 (13.5.79) via `golden.json`.

The same CTest builds `fallback.cu` as a relocated consumer. CUDA documents
round-up for unrecognized E8M0 rounding codes. The fixture checks the four
recognized codes and raw codes `4`, `7`, `0x80000000`, and `0xffffffff`.
It covers scalar and two-lane float, double, and BF16 inputs under both
saturation modes. The 144 bytes in `rounding_fallback_gb10_hex` were captured
from the same source with CUDA 13.5.79 on GB10 (`nvcc -std=c++17 -arch=sm_121a`).

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that wrong rounding mode (`cudaRoundPosInf` -> `cudaRoundZero`), wrong
saturation mode (`__NV_NOSAT` -> `254`), and wrong subnormal widening (`0x0040`
-> `0x0000`) are each detected. The fallback control changes only the handling
of unrecognized rounding codes to round-toward-zero.

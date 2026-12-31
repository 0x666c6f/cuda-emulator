# Relocated Packed UE5M3x2 Free-Conversion Lane-Order, Saturation, and Special-Value Boundaries

Verifies all six packed `ue5m3x2` free conversion functions in `cuda_fp8.h`
from a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation:

- `__nv_cvt_float2_to_ue5m3x2`
- `__nv_cvt_double2_to_ue5m3x2`
- `__nv_cvt_half2raw_to_ue5m3x2`
- `__nv_cvt_bfloat162raw_to_ue5m3x2`
- `__nv_cvt_ue5m3x2_to_halfraw2`
- `__nv_cvt_ue5m3x2_to_bf162raw`

Uses asymmetric lane pairs across `__NV_NOSAT`/`__NV_SATFINITE`, all four
`cudaRoundMode` values, subnormal lower boundaries, normal midpoints,
FP16-overflowing codes (`248..254`), MAXNORM/overflow saturation boundaries,
infinities, signed qNaN/sNaN payloads, and all 256 widening codes paired
asymmetrically plus explicit special pairs.

**Evidence distinction**: `golden.json` records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) `cuda_fp8.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware
captures (such as `tests/fp8x2_ue5m3_packed/gb10.json`).

Four negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong overflow rounding mode,
and wrong infinity saturation mode are each detected.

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

The original boundary controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing lane swap, widening lane swap, wrong overflow rounding mode,
and wrong infinity saturation mode are each detected.

The same relocated CTest runs `mixed.cu` against `mixed-gb10.hex`. For
float, double, and BF16, one lane holds the first source value above
the upper midpoint at 118784 and the other holds the tie at 1.1875.
Half uses infinity for the overflowing lane because its finite range
ends below that midpoint. The 64 packed words cover both lane orders,
both saturation modes, and all four rounding modes. Each hex row has
two lane orders of four little-endian words in double, float, half, BF16
order. CUDA 13.5.79 on GB10 (`nvcc -std=c++17 -arch=sm_121a`) produced
these bytes, which also match CUDA 13.5.1 host exactly.

The narrowing-lane-swap control must reverse only the float words.
Disabling finite saturation must change only the overflowing lane of
the finite sources in the SATFINITE nearest-even and round-up rows.

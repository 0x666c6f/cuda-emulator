# Relocated Cross-TU Packed FP16x2 Transport Check

Verifies packed FP16x2 (`__half2`) values produced in `tu_pack.cpp`
(`cuda_fp16.h -> cuda_runtime.h`) via `__halves2half2`, `__floats2half2_rn`,
`__float22half2_rn`, `__lows2half2`, `__highs2half2`, and array output, then
transferred across a consumer translation-unit boundary into `tu_unpack.cpp`
(`cuda_runtime.h -> cuda_fp16.h`) from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping BF16 transport and
`CUDA_EMU_ENABLE_HALF_CLASSES` FP16 class ABI separate).

`tu_unpack.cpp` checks exact 4-byte representation, `sizeof`/`alignof` layout,
low/high lane extraction (`__low2half`, `__high2half`, `__low2half2`,
`__high2half2`), and exact widened `float2` bits (`__half22float2`).

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp16.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated `half.h` and verify
that `__halves2half2`, `__floats2half2_rn`, and `__half22float2` lane swaps
are detected.

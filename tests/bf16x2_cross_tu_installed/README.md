# Relocated Cross-TU Packed BF16x2 Transport Check

Verifies packed BF16x2 (`__nv_bfloat162`) values
produced in `tu_pack.cpp` (`cuda_bf16.h -> cuda_fp16.h`) via
`__halves2bfloat162`, `__floats2bfloat162_rn`, `__float22bfloat162_rn`,
`__lows2bfloat162`, `__highs2bfloat162`, and array output, then transferred
across a consumer translation-unit boundary into `tu_unpack.cpp`
(`cuda_fp16.h -> cuda_bf16.h`) from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping `CUDA_EMU_ENABLE_HALF_CLASSES` /
BF16 class ABI separate).

`tu_unpack.cpp` checks exact 4-byte representation, `sizeof`/`alignof` layout,
low/high lane extraction (`__low2bfloat16`, `__high2bfloat16`,
`__low2bfloat162`, `__high2bfloat162`), and exact widened `float2` bits
(`__bfloat1622float2`).

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_bf16.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated `cuda_bf16.h` and verify
that `__halves2bfloat162`, `__floats2bfloat162_rn`, and `__bfloat1622float2`
lane swaps are detected.

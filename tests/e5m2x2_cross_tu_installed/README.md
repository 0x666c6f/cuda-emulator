# Relocated Cross-TU Packed E5M2x2 Transport Check

Verifies packed E5M2x2 (`__nv_fp8x2_storage_t`) values produced in `tu_pack.cpp`
(`cuda_fp8.h -> cuda_fp6.h -> cuda_fp4.h`) across both saturation modes
(`__NV_NOSAT`, `__NV_SATFINITE`) and all four source types, then unpacked and
widened in `tu_unpack.cpp` (`cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h`) across a
consumer translation-unit boundary from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds.

Note: `struct __nv_fp8x2_e5m2` remains pending in PR #276; this fixture covers
the merged `__nv_fp8x2_storage_t` packed E5M2x2 transport and free conversions.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that both narrowing and widening lane swaps are detected.

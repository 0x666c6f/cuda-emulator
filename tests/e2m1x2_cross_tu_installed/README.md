# Relocated Cross-TU Packed E2M1x2 Transport Check

Verifies packed E2M1x2 (`__nv_fp4x2_storage_t`) values produced in `tu_pack.cpp`
(`cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h`) and unpacked in `tu_unpack.cpp`
(`cuda_fp8.h -> cuda_fp6.h -> cuda_fp4.h`) across a consumer translation-unit
boundary from a relocated `find_package(cuda_emulator CONFIG REQUIRED)`
installation, in both default and `CUDA_EMU_ENABLE_VECTORS` builds.

Note: `struct __nv_fp4x2_e2m1` remains pending in PR #250; this fixture covers
the merged `__nv_fp4x2_storage_t` packed E2M1x2 transport and free conversions.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp4.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `cuda_fp4.h` and verify
that both narrowing and widening lane swaps are detected.

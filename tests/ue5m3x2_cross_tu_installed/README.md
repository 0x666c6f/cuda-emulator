# Relocated Cross-TU Packed UE5M3x2 Transport Check

Verifies packed UE5M3x2 (`__nv_fp8x2_storage_t`) values produced in `tu_pack.cpp`
(`cuda_fp8.h -> cuda_fp6.h -> cuda_fp4.h`) across both saturation modes
(`__NV_NOSAT`, `__NV_SATFINITE`), all four `cudaRoundMode` values, and all
four source types (`float2`, `double2`, `__half2_raw`, `__nv_bfloat162_raw`),
then unpacked and widened to both `__half2_raw` and `__nv_bfloat162_raw` in
`tu_unpack.cpp` (`cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h`) across a consumer
translation-unit boundary from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that narrowing and widening (`__half2_raw` and `__nv_bfloat162_raw`) lane swaps
are detected.

GB10 parity: `gb10.cu` runs the same cases in a kernel, with inputs loaded at run time, and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `df11179e2053d5fef7b29f0842e458fe120ad29f53d1d574dc985df6e8e62399`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.

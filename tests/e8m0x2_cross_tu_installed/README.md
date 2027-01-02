# Relocated Cross-TU Packed E8M0x2 Transport Check

Verifies packed E8M0x2 (`__nv_fp8x2_storage_t`) values produced in `tu_pack.cpp`
(`cuda_fp8.h -> cuda_fp6.h -> cuda_fp4.h`) across both saturation modes
(`__NV_NOSAT`, `__NV_SATFINITE`), all four `cudaRoundMode` values, and all
three source types (`float2`, `double2`, `__nv_bfloat162_raw`), then unpacked
and widened in `tu_unpack.cpp` (`cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h`)
across a consumer translation-unit boundary from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host `cuda_fp8.h` (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `cuda_fp8.h` and verify
that both narrowing and widening lane swaps are detected.

GB10 parity: `gb10.cu` runs the same cases in a kernel, with inputs loaded at run time, and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `cc0c86aca4453e5befba154529e0eda637c4359d5cc2dc2bab3842e089b8817f`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.

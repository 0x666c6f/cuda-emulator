# cuda/std/simd (CUDA 13.5 `<cuda/std/__simd_>`)

GB10-verified compile and lane-value fixtures for CUDA 13.5's `cuda::std::simd` implementation.

## What CUDA 13.5 actually exposes

Measured against `/usr/local/cuda-13.5/include/cccl` and `/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_121a`:

- **Header:** CUDA 13.5 does **not** ship a public `<cuda/std/simd>` header yet. The implementation lives in internal `<cuda/std/__simd_>` (namespace `cuda::std::simd`).
- **ABIs:** `fixed_size<N>` (`__fixed_size<N>`) for `N > 0`, and `native<T>` which is an alias for `fixed_size<1>`.
- **Vectorizable element types:** standard integers (`int8_t`..`uint64_t`), `float`, `double`, extended floating-point types where available, and `cuda::std::complex<T>`. `bool`, cv-qualified types, and user structs are rejected.
- **Operations:** `vec<T, N>`, `mask<T, N>`, `rebind_t`, `resize_t`, `alignment_v`, `unchecked_load`/`unchecked_store`, `partial_load`/`partial_store` (span and masked), `permute`, `compress`, `expand`, `cat`, `chunk`, `select`, `all_of`/`any_of`/`none_of`, `reduce`/`reduce_count`/`reduce_min`/`reduce_max`/`reduce_min_index`/`reduce_max_index`, `to_ullong`/`to_bitset`, `min`/`max`/`minmax`/`clamp`, and elementwise math (`abs`, `sqrt`, `copysign`, `fma`, etc.).

## GB10 parity & fixtures

All 4 case groups (134 64-bit words) in `cases.h` compile with `/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a` and match the GB10 bit-for-bit (`golden.txt`, captured via `gpuq` dev job 442):

```sh
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a tests/libcudacxx_simd/device.cu -o simd_gpu
gpuq run --class dev --owner "emu-device-lib" --name "simd-gb10-capture" --max-minutes 2 -- bash -c './simd_gpu > simd_gpu.out'
```

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl && cmake --build build --target libcudacxx_simd
ctest --test-dir build -R '^libcudacxx_simd' --output-on-failure --no-tests=error
```

- `libcudacxx_simd`: compares CPU emulator outputs against `golden.txt` across 4 warp orders (`legacy`, `ascending`, `descending`, `interleaved:3`) covering `fixed_size_types`, `lane_order_and_memory`, `masks_and_reductions`, and `float_specials_and_math`.
- `libcudacxx_simd_refused`: verifies 10 unsupported forms fail to compile with `g++`.
- `libcudacxx_simd_fault`: compiles with `-DCUDA_EMU_SIMD_FAULT_LANE` (swapping lanes 0 and 1) and verifies only `lane_order_and_memory` diverges from `golden.txt`.
- `libcudacxx_simd_installed`: installs `cuda_emulator` into a clean temporary prefix, runs `tools/check_core.py --package`, builds a standalone `find_package(cuda_emulator REQUIRED CONFIG)` consumer with zero source-tree links, verifies all 4 GB10 job 442 cases across 4 warp schedules, verifies all 10 unsupported public forms fail against the installed prefix, and catches the swapped-lane control.

## Measured CUDA 13.5 and emulator gaps

| Gap | Detail |
|---|---|
| Public `<cuda/std/simd>` header absent (CUDA 13.5) | `#include <cuda/std/simd>` fails to compile on both `nvcc 13.5` and `g++`; callers must include `<cuda/std/__simd_>`. |
| `native<T>` width (CUDA 13.5) | `native<T>` is aliased to `fixed_size<1>` for all types (1 lane). |
| Device lambda generator (CUDA 13.5 `nvcc`) | Passing an unannotated device lambda to `vec<T, N>(gen)` fails on `nvcc 13.5` without `--expt-relaxed-constexpr`; a `__host__ __device__` functor compiles cleanly. |
| `alignment_v` value (emulator vs `nvcc 13.5`) | `alignment_v<vec<int, 4>>` is `32` on `nvcc 13.5` (`_CCCL_CTK_AT_LEAST(12, 9)`), but `16` on `g++` without `<cuda_runtime_api.h>` on the include path (`_CCCL_HAS_CTK() == 0`). |
| Device SIMD intrinsics for transcendental math (emulator) | On `g++` host compilation, `fixed_size` operations execute the portable scalar fallback rather than SM90+/SM120f packed PTX intrinsics; integer/bitwise/load/store/mask/exact-float cases match GB10 bit-for-bit (`gpuq` job 442), while transcendental math functions still use the host C library. |

## Standalone `main` dependencies (pinned, independent of `#220` and `#297`)

`<cuda/std/__simd_>` compiles and passes all 134 GB10 job 442 words, the swapped-lane control, and all 10 unsupported-form probes on current `main` without `#220` or `#297` when two preprocessor flags are pinned:

1. **`-DCCCL_DISABLE_FP16_SUPPORT`:** `emu/include/cuda_runtime_api.h` defines `CUDART_VERSION 13050`, causing CCCL's `<cuda/std/__cccl/extended_data_types.h>` to enable extended FP16/BF16/FP8/FP6 probes that expect `__half::__x` / `__nv_bfloat16::__x` and complete `__nv_fp8_e5m2` / `__nv_fp8_e8m0` / `__nv_fp6_e2m3` definitions.
2. **`-DCUDA_EMU_ENABLE_VECTORS`:** with `CUDART_VERSION 13050`, `<cuda/std/__simd_>` -> `<cuda/std/tuple>` -> `<cuda/std/__tuple_dir/vector_types.h>` specializes `tuple_size` / `tuple_element` for CUDA vector types (`char1`, etc.).

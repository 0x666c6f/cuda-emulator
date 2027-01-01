# cuda/std/linalg (CUDA 13.5)

GB10-verified compile and exact small-vector/small-matrix probes for CUDA 13.5's `<cuda/std/linalg>` header.

## What CUDA 13.5 actually exposes

Measured against `/usr/local/cuda-13.5/include/cccl/cuda/std/linalg` and `/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_121a`:

- **Shipped public header:** `<cuda/std/linalg>` (compiles on both `nvcc 13.5 -arch=sm_121a` and `g++`).
- **Shipped entry points (only the 4 `mdspan` view adaptors and their accessors/layout):**
  - `cuda::std::linalg::scaled` and `scaled_accessor`
  - `cuda::std::linalg::conjugated` and `conjugated_accessor` (with P3050 passthrough optimization for arithmetic types and double-conjugation self-annihilation)
  - `cuda::std::linalg::transposed` and `layout_transpose` (for rank-2 `mdspan` with `layout_right`, `layout_left`, or `layout_stride`)
  - `cuda::std::linalg::conjugate_transposed`

## GB10 parity & fixtures

All 4 adaptor cases (95 64-bit words, including noncontiguous `layout_stride` 1D vectors and 2D matrices) in `cases.h` match the GB10 (`sm_121a`, CUDA 13.5) bit-for-bit (`golden.txt`, captured via `gpuq` dev job 406):

```sh
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a tests/libcudacxx_linalg/device.cu -o linalg_gpu
gpuq run --class dev --owner "emu-device-lib" --name "linalg-gb10-capture" --max-minutes 2 -- bash -c './linalg_gpu > linalg_gpu.out'
```

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl && cmake --build build --target libcudacxx_linalg
ctest --test-dir build -R '^libcudacxx_linalg' --output-on-failure --no-tests=error
```

- `libcudacxx_linalg`: compares CPU emulator outputs against `golden.txt` across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) covering `scaled_vectors`, `conjugated_vectors`, `transposed_matrices`, and `conjugate_transposed_matrices` (including noncontiguous `layout_stride` indexing and signed zeros).
- `libcudacxx_linalg_fault`: compiles with `-DCUDA_EMU_LINALG_FAULT_CONJ` and verifies only `conjugated_vectors` diverges from `golden.txt`.
- `libcudacxx_linalg_installed`: installs `cuda_emulator` into a clean temporary prefix, runs `tools/check_core.py --package`, builds a standalone `find_package(cuda_emulator REQUIRED CONFIG)` consumer without linking or including the source tree, verifies all 4 GB10 job 406 cases across 4 warp schedules, and verifies a wrong-stride control (`-DCUDA_EMU_LINALG_FAULT_WRONG_STRIDE`) diverges only in `transposed_matrices`.
- `libcudacxx_linalg_refused`: verifies 12 unsupported/absent forms fail to compile.

## Device exclusions, absent operations, and CUDA 13.5 bugs

| Item | Status in CUDA 13.5 |
|---|---|
| C++26 BLAS algorithms (`dot`, `dotc`, `scale`, `add`, `copy`, `swap_elements`, `matrix_vector_product`, `matrix_product`, `symmetric_matrix_vector_product`, `triangular_matrix_vector_solve`, `vector_abs_sum`, `vector_two_norm`, `vector_idx_abs_max`, `matrix_frob_norm`, `matrix_one_norm`, `matrix_inf_norm`, triangle/diagonal tags) | **Absent** — not shipped in CUDA 13.5 `<cuda/std/linalg>`. |
| `<cuda/linalg>` (non-`std` header) | **Absent** — only `<cuda/std/linalg>` exists. |
| `transposed` on custom 2D layouts (`__transposed_layout<_Layout>`) | **Broken in CUDA 13.5** — `transposed.h` references `__OriginalMapping::__extents_type` and `__layout_type::template __mapping` (typos for `extents_type` and `mapping`). |
| `transposed` on `layout_transpose<_NestedLayout>` | **Broken in CUDA 13.5** — `__transposed_layout<layout_transpose<_NestedLayout>>` omits `__mapping(...)`. |
| `transposed` on padded layouts (`layout_left_padded`, `layout_right_padded`) | **Unsupported in CUDA 13.5** (`// TODO add support for padded layouts`). |

## Standalone `main` dependencies (pinned, independent of `#220`)

`<cuda/std/linalg>` compiles and passes all 95 GB10 job 406 words + conjugation and wrong-stride controls on current `main` without `#220` when two preprocessor flags are pinned:

1. **`-DCCCL_DISABLE_FP16_SUPPORT`:** `emu/include/cuda_runtime_api.h` defines `CUDART_VERSION 13050`, causing CCCL's `<cuda/std/__cccl/extended_data_types.h>` to enable extended FP16/BF16/FP8/FP6 probes that expect `__half::__x` / `__nv_bfloat16::__x` and complete `__nv_fp8_e5m2` / `__nv_fp8_e8m0` / `__nv_fp6_e2m3` definitions.
2. **`-DCUDA_EMU_ENABLE_VECTORS`:** with `CUDART_VERSION 13050`, `<cuda/std/mdspan>` -> `<cuda/std/tuple>` -> `<cuda/std/__tuple_dir/vector_types.h>` specializes `tuple_size` / `tuple_element` for CUDA vector types (`char1`, etc.).

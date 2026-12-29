# PCG in `<cuda/random>` (CUDA 13.5)

GB10-verified compile and exact seeded-output/state-transition probes for CUDA 13.5's public PCG random engine.

## What CUDA 13.5 actually exposes

Measured against `/usr/local/cuda-13.5/include/cccl/cuda/random` (`cuda/__random/pcg_engine.h`) and `/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_121a`:

- **Public header:** `<cuda/random>` (compiles on both `nvcc 13.5 -arch=sm_121a` and `g++`).
- **Public PCG declarations:**
  - `cuda::pcg64_engine<AHi, ALo, CHi, CLo>` (128-bit state, 64-bit PCG XSL RR output)
  - `cuda::pcg64` (default alias with `default_seed = 0xcafef00dd15ea5e5ULL`; documented 10,000th draw `11135645891219275043ULL`)
  - Methods: `min()`, `max()`, default/`result_type`/`SeedSequence` constructors and `seed()`, `operator()()`, `discard(unsigned long long)`, `operator==`/`operator!=`, and host `operator<<`/`operator>>`.

## GB10 parity & fixtures

All 7 cases (332 64-bit words) in `cases.h` match the GB10 (`sm_121a`, CUDA 13.5) bit-for-bit (`golden.txt`, captured via `gpuq` dev job 391):

```sh
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a tests/libcudacxx_pcg/device.cu -o pcg_gpu
gpuq run --class dev --owner "emu-device-lib" --name "pcg64-gb10-capture" --max-minutes 2 -- bash -c './pcg_gpu > pcg_gpu.out'
```

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl && cmake --build build --target libcudacxx_pcg
ctest --test-dir build -R '^libcudacxx_pcg' --output-on-failure --no-tests=error
```

- `libcudacxx_pcg`: compares CPU emulator outputs against `golden.txt` across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) covering `default_first_64`, `default_10000th_and_discard`, `explicit_seeds`, `reseed_and_eq`, `discard_transitions`, `seed_sequence`, and `custom_engine`, plus host stream round-trip and independent 128-bit PCG XSL RR checks.
- `libcudacxx_pcg_changed_seed`: compiles with `-DCUDA_EMU_PCG_FAULT_CHANGED_SEED` (seed `42` -> `43` in `explicit_seeds`) and verifies that only `explicit_seeds` diverges from `golden.txt`.
- `libcudacxx_pcg_installed`: installs `cuda_emulator` into a clean temporary prefix, runs `tools/check_core.py --package`, builds a standalone `find_package(cuda_emulator REQUIRED CONFIG)` consumer without linking or including the source tree, and verifies all 7 GB10 job 391 cases + the changed-seed control.
- `libcudacxx_pcg_refused`: verifies 6 missing PCG forms fail to compile.

## Missing PCG forms (measured gaps in CUDA 13.5)

| Form | Status in CUDA 13.5 |
|---|---|
| `cuda::pcg32`, `cuda::pcg32_engine`, `cuda::pcg32_fast`, `cuda::pcg64_fast`, `cuda::pcg64_oneseq`, `cuda::pcg64_unique` | **Absent** — only `cuda::pcg64` and `cuda::pcg64_engine` exist. |
| `cuda::std::pcg64` / `cuda::std::pcg32` | **Absent** — PCG lives in `cuda::` via `<cuda/random>`, not `cuda::std::`. |
| Runtime stream selection (`pcg64(seed, stream)`, `set_stream(...)`) | **Absent** — increment `_CHi, _CLo` is fixed at compile time by template parameters. |
| `backstep(...)` / negative jump | **Absent** — `discard` accepts `unsigned long long` only. |

## Standalone `main` dependency note (without `#220`)

`<cuda/random>` (`cuda::pcg64` / `cuda::pcg64_engine`) does **not** require `#220`'s `<cuda/std/__cccl/compiler.h>` wrapper on current `main`, **provided** `-DCCCL_DISABLE_FP16_SUPPORT` is defined.

**Exact blocker for unflagged `<cuda/random>` on current `main`:**
1. `emu/include/cuda_runtime_api.h` defines `CUDART_VERSION 13050`, so CCCL's `<cuda/std/__cccl/extended_data_types.h>` sets `_CCCL_HAS_CTK() = 1` and enables `_CCCL_HAS_NVFP16()`, `_CCCL_HAS_NVBF16()`, `_CCCL_HAS_NVFP8()`, `_CCCL_HAS_NVFP6()`, and `_CCCL_HAS_NVFP4()`.
2. `<cuda/random>` pulls in `<cuda/std/random>` -> `<cuda/std/__cmath/isnan.h>` and `<cuda/std/__floating_point/storage.h>`, which require:
   - `struct __half` and `struct __nv_bfloat16` with member `__x` (default `emu/half.h` has `typedef half __half;`, and `CUDA_EMU_ENABLE_HALF_CLASSES` names the field `raw` rather than `__x`), and
   - complete definitions of `__nv_fp8_e5m2`, `__nv_fp8_e8m0`, and `__nv_fp6_e2m3` (not yet defined in `emu/include/cuda_fp8.h` / `emu/include/cuda_fp6.h`).
3. Defining `-DCCCL_DISABLE_FP16_SUPPORT` disables `_CCCL_HAS_NVFP16()` (and transitively the NVBF16/NVFP8/NVFP6/NVFP4 probes in `extended_data_types.h`), allowing clean installed Release and Debug consumers on `main` to verify all 332 GB10 words and the changed-seed control without `#220`.

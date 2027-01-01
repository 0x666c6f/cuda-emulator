# CUDA 13.5 `<cuda/std/array>` Relocated CPU Acceptance Fixture

Verifies CUDA 13.5 `<cuda/std/array>` compile signatures and 32 fixed-array runtime cases (`const_access`, `iteration`, `mutation_and_ops`, `zero_size`) from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `const`/mutable access (`operator[]`, `front`, `back`, `data`, `at`), iterators (`begin`/`end`, `cbegin`/`cend`, `rbegin`/`rend`, `crbegin`/`crend`), deduction guide, `to_array`, `get<I>` across all 4 value categories, `cuda::std`/`std` tuple protocol, and `array<T, 0>` specialization; 3 wrong-signature controls (`GET_OOB`, `ZERO_GET`, `CONST_DATA`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=a1fadb6e38256613...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) with a deliberate wrong-order control (`CUDA_EMU_ARRAY_FAULT_WRONG_ORDER`) caught strictly in `iteration`.
- **Relocated package isolation (`libcudacxx_array_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`ldd`, `CMakeCache.txt`, `-H`) in Debug and Release.
- **SDK-backed gaps kept separate:** C++20 `operator<=>` is absent in CUDA 13.5 `<cuda/std/array>`, `array<const T, 0>::fill()` is static-assert rejected, and out-of-bounds `at()` uses `_CCCL_THROW`.

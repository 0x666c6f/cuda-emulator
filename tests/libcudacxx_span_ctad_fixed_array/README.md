# `libcudacxx_span_ctad_fixed_array`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/span>` class template argument deduction (CTAD) on cv-qualified fixed C arrays (`T[N]`, `const T[N]`, `volatile T[N]`, `const volatile T[N]`) and `cuda::std::array` (including `const`, `volatile`, and zero-length `array<T, 0>`) in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Coverage & Controls
- **32 cases** across 4 groups (`c_array_cv_ctad`, `cuda_array_cv_ctad`, `ctad_bytes_and_pointer_identity`, `ctad_deduced_traits_and_subarray`), verifying exact deduced cv-qualification, static extent, pointer identity, and `as_bytes()`/`as_writable_bytes()` byte extents.
- **4 CTest targets** under `CUDA_EMULATOR_LIBCUDACXX`:
  - `libcudacxx_span_ctad_fixed_array_replay`: 32/32 exact across 4 warp schedules (`TOTAL=f66b2fb4a99451a346de0246a7ea1a3375fb336663c13686575273ae3bb6ee20`).
  - `libcudacxx_span_ctad_fixed_array_dynamic_extent`: planted dynamic-extent substitution caught strictly in `c_array_cv_ctad`.
  - `libcudacxx_span_ctad_fixed_array_wrong_signatures`: rejects dropped-const (`const Item (&)[6]`, `const cuda::std::array<Item, 4>&`) and dynamic-extent assertions.
  - `libcudacxx_span_ctad_fixed_array_installed`: relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumer verifying `tools/check_core.py --package`, `ldd`, `-H` header isolation, replay, dynamic-extent, and compile-time controls.

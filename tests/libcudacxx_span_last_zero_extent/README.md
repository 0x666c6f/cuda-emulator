# `libcudacxx_span_last_zero_extent`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/span>` fixed-extent `last<0>()` from nonempty static and dynamic spans (exact one-past-end pointer, static zero extent, zero `size()`/`size_bytes()`, `const` and byte-view propagation) in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Coverage & Controls
- **32 cases** across 4 groups (`static_nonempty_last0`, `dynamic_nonempty_last0`, `nonzero_subspan_and_chained_last0`, `const_conversion_and_bytes_last0`).
- **4 CTest targets** under `CUDA_EMULATOR_LIBCUDACXX`:
  - `libcudacxx_span_last_zero_extent_replay`: 32/32 exact across 4 warp schedules (`TOTAL=75dfe55d0e71ac70fa2df55637613df1b3affd092574bac705d36e42820b2bff`).
  - `libcudacxx_span_last_zero_extent_base_ptr_subst`: planted base-pointer substitution control caught strictly in `static_nonempty_last0`.
  - `libcudacxx_span_last_zero_extent_wrong_signatures`: rejects dropped-const, dynamic-extent assertion, and OOB `last<7>()` controls.
  - `libcudacxx_span_last_zero_extent_installed`: relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumer verifying `tools/check_core.py --package`, `ldd`, `-H` header isolation, replay, base-pointer substitution, and compile-time controls.

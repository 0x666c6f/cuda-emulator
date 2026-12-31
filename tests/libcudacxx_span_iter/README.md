# CUDA 13.5 `<cuda/std/span>` Iteration & Element Access Relocated Acceptance Fixture

Verifies CUDA 13.5 `<cuda/std/span>` device-callable iteration and element access across empty and nonempty spans, shallow-const `const span<T>` vs. `span<const T>`, and random-access iterator arithmetic from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `operator[]`, `front`, `back`, `at`, `data`, `begin`/`end`, `rbegin`/`rend` (`noexcept` and cv return types); 3 const-mutation controls (`INDEX`, `FRONT`, `ITER`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=7fde6a5d45b1787c...`):** `forward_iteration`, `reverse_iteration`, `element_access`, and `empty_spans` replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with off-by-one control (`CUDA_EMU_SPAN_ITER_FAULT_OFF_BY_ONE`) caught strictly in `forward_iteration`.
- **Relocated package isolation (`libcudacxx_span_iter_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

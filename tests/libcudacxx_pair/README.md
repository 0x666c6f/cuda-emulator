# CUDA 13.5 `cuda::std::pair` Relocated Acceptance Fixture

Verifies CUDA 13.5 `cuda::std::pair` construction, element access, cv/reference signatures, and swap/comparisons across 32 runtime cases (`construction`, `element_access`, `cv_and_refs`, `assign_swap_compare`) from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `first`/`second` and `get<I>`/`get<T>` across `&`, `const&`, `&&`, `const&&`, reference-holding `pair<T&, const U&>` and `pair<T&, U&&>`, `make_pair` decay, and CTAD; 3 compile-time controls (`MUTATE_CONST_FIRST`, `GET_OOB`, `AMBIGUOUS_TYPE`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=9343a24b1901eacc...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with swapped-element control (`CUDA_EMU_PAIR_FAULT_SWAPPED_ELEMENT`) caught strictly in `element_access`.
- **Relocated package isolation (`libcudacxx_pair_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

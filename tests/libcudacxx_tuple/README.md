# CUDA 13.5 `<cuda/std/tuple>` Traits & `get` Overloads Relocated Acceptance Fixture

Verifies CUDA 13.5 `<cuda/std/tuple>` traits (`tuple_size`, `tuple_element` across `T`, `const`, `volatile`, `const volatile`) and `cuda::std::get<I>`/`get<T>` overloads across `&`, `const&`, `&&`, and `const&&` from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `tuple_size_v`/`tuple_element_t` cv-qualifier propagation, all 8 `get<I>`/`get<T>` overloads for `tuple` and `pair` (`noexcept`), and reference-collapsing tuples (`tie`, `forward_as_tuple`, `tuple<T&, const T&, T&&>`); 4 compile-time wrong-overload controls (`AMBIGUOUS_TYPE`, `MISSING_TYPE`, `CONST_TO_MUT`, `RVAL_TO_LVAL`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=0ed7903730f873f6...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with runtime wrong-overload control (`CUDA_EMU_TUPLE_FAULT_WRONG_OVERLOAD`) caught strictly in `get_type_overloads`.
- **Relocated package isolation (`libcudacxx_tuple_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

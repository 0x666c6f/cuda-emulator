# CUDA 13.5 `<cuda/std/span>` Relocated Acceptance Fixture

Verifies CUDA 13.5 `<cuda/std/span>` compile signatures and 32 runtime cases (`extents_and_construction`, `subspan_static`, `subspan_dynamic`, `cv_and_bytes`) from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** static/dynamic extents (`sizeof(span<T, N>) == sizeof(T*)`), `first`/`last`/`subspan` static and dynamic extent propagation, cv/extent conversion traits, and `as_bytes`/`as_writable_bytes`; 3 invalid-conversion controls (`DROP_CONST`, `DYN_TO_STATIC_IMPLICIT`, `WRITABLE_BYTES_CONST`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=ed66319c66d3b07d...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with wrong-offset control (`CUDA_EMU_SPAN_FAULT_WRONG_OFFSET`) caught strictly in `subspan_dynamic`.
- **Relocated package isolation (`libcudacxx_span_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

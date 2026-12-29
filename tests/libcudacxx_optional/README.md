# CUDA 13.5 `<cuda/std/optional>` Relocated Acceptance Fixture

Verifies CUDA 13.5 `<cuda/std/optional>` compile signatures and 32 engagement & non-trivial lifetime cases (`construction`, `reset_and_lifetime`, `emplace_and_swap`, `observers_and_monadic`) from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `operator*` and `value()` across `&`, `const&`, `&&`, `const&&`, `operator->`, `has_value()`/`operator bool()`/`reset()` (`noexcept`), `emplace`, `make_optional`, `value_or`, and monadic `transform`/`and_then`/`or_else`; 3 wrong-signature controls (`CONST_DEREF`, `RVAL_DEREF`, `NULLOPT_BOOL`) rejected.
- **32 engagement & lifetime cases (`golden.txt`, `TOTAL` `sha256=e94da374643c0700...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) with missed-destruction control (`CUDA_EMU_OPT_FAULT_MISSED_DTOR`) caught strictly in `reset_and_lifetime`.
- **Relocated package isolation (`libcudacxx_optional_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

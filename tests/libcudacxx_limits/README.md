# CUDA 13.5 `<cuda/std/limits>` (`cuda::std::numeric_limits`) Relocated Fixture

Verifies CUDA 13.5 `cuda::std::numeric_limits` specializations, compile-time members, and 32 exact boundary-constant & IEEE-754 bit-pattern cases (`integer_bounds`, `float_bits`, `double_bits`, `cv_and_traits`) from relocated Debug and Release installations:

- **Compile-time specializations (`cases.h`):** `bool`, signed/unsigned 8/16/32/64-bit integers, `float`, `double`, cv-qualified types, and unspecialized `UserTag`; 3 wrong-constant controls (`FLOAT_DIGITS`, `INT32_MAX`, `USER_SPECIALIZED`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=8345f8731be6fba9...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with runtime wrong-constant control (`CUDA_EMU_LIMITS_FAULT_WRONG_CONSTANT`, 1-ULP `double::epsilon()` flip) caught strictly in `double_bits`.
- **Relocated package isolation (`libcudacxx_limits_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

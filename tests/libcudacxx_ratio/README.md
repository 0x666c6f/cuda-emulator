# `<cuda/std/ratio>` Normalization & Arithmetic Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/ratio>` signed-denominator normalization, GCD reduction, SI prefix typedefs (`atto`..`exa`), `ratio_{add,subtract,multiply,divide}`, and comparisons in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_ratio_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_ratio_wrong_ratio`: verifies `-DCUDA_EMU_RATIO_FAULT_WRONG_RATIO` (`ratio<6,8>::num` vs `ratio<6,-8>::num`) is caught strictly in `normalization_and_signs`.
- `libcudacxx_ratio_wrong_signatures`: verifies exact signatures compile and 3 compile-time wrong-ratio controls (`ZERO_DENOM`, `DIVIDE_BY_ZERO`, `WRONG_REDUCED_TYPE`) are rejected.
- `libcudacxx_ratio_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-ratio and compile-time controls across 4 schedules.

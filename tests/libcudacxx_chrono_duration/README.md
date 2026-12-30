# `<cuda/std/chrono>` Duration Construction & Signed `duration_cast` Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/chrono>` duration construction, lossless period conversions, positive and negative truncating integer `duration_cast` (decimal and non-decimal rational periods), `floor`/`ceil`/`round`/`abs`, and mixed-period arithmetic in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_chrono_duration_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_chrono_duration_wrong_ratio`: verifies `-DCUDA_EMU_CHRONO_FAULT_WRONG_RATIO` (`ratio<1,100>` vs `ratio<1,1000>`) is caught strictly in `positive_and_negative_cast`.
- `libcudacxx_chrono_duration_wrong_signatures`: verifies exact signatures compile and 3 compile-time wrong-ratio/lossy controls (`ZERO_DENOM`, `NEGATIVE_RATIO`, `IMPLICIT_LOSSY`) are rejected.
- `libcudacxx_chrono_duration_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-ratio and compile-time controls across 4 schedules.

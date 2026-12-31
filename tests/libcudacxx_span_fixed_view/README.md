# `<cuda/std/span>` Fixed-Extent `first<N>`/`last<N>` on Nonzero-Offset Subspans Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/span>` fixed-extent `first<N>()` and `last<N>()` views on nonzero-offset static and dynamic subspans (8-byte `struct Pair32` and 2-byte `int16_t` elements), zero-length `first<0>()`/`last<0>()` pointer preservation, 4-deep nested views, `const` propagation, and `as_bytes()` lengths in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_span_fixed_view_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_span_fixed_view_wrong_offset`: verifies `-DCUDA_EMU_SPANFV_FAULT_WRONG_OFFSET` is caught strictly in `static_subspan_first_last`.
- `libcudacxx_span_fixed_view_wrong_signatures`: verifies exact signatures compile and 3 compile-time OOB/const controls (`FIRST_OOB`, `LAST_OOB`, `MUTATE_CONST`) are rejected.
- `libcudacxx_span_fixed_view_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-offset and OOB/const controls across 4 schedules.

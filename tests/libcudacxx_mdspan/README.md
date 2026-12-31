# `<cuda/std/mdspan>` Mixed Extents & `layout_stride` Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/mdspan>` mixed static/dynamic extents (`extents<size_t, 2, dynamic_extent, 3>`), `layout_right`, `layout_left`, noncontiguous/transposed `layout_stride` exact offsets, zero dynamic extent, rank-0 scalar, and const/extent conversions in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_mdspan_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_mdspan_wrong_stride`: verifies `-DCUDA_EMU_MDSPAN_FAULT_WRONG_STRIDE` (`{29, 7, 2}` vs `{30, 7, 2}`) is caught strictly in `layout_stride_noncontiguous`.
- `libcudacxx_mdspan_wrong_signatures`: verifies exact signatures compile and 3 compile-time const/rank controls (`MUTATE_CONST`, `WRONG_RANK`, `DROP_CONST`) are rejected.
- `libcudacxx_mdspan_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-stride and const/rank controls across 4 schedules.

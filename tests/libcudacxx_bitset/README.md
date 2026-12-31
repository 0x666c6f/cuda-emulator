# `<cuda/std/bitset>` Cross-Word Indexing & Count Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/bitset>` cross-word indexing around 64-bit word boundaries (`63|64`, `127|128`), cross-word shifts (`<<`, `>>`), `count()`/`all()`/`any()`/`none()`, `to_ullong()`, and partial top-word masking across `bitset<{0,64,65,128,130}>` in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_bitset_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_bitset_wrong_index`: verifies `-DCUDA_EMU_BITSET_FAULT_WRONG_INDEX` (bit `63` vs `64`) is caught strictly in `word_boundary_indexing`.
- `libcudacxx_bitset_wrong_signatures`: verifies exact signatures compile and 3 compile-time const/width controls (`MUTATE_CONST`, `CROSS_WIDTH_ASSIGN`, `CROSS_WIDTH_BITWISE`) are rejected.
- `libcudacxx_bitset_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-index and const/width controls across 4 schedules.

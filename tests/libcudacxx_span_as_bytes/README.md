# `libcudacxx_span_as_bytes`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/span>` fixed-extent `as_bytes` and `as_writable_bytes` views across 8-byte `struct Record`, `uint64_t[3]`, `int16_t[5]`, zero-extent `span<Record, 0>` / `span<const Record, 0>`, nonzero-offset `subspan<1, 2>()`, byte-view `first<8>()` / `last<8>()` / `subspan<16, 8>()`, idempotent round-trips, full little-endian object representations, and neighbor-preserving byte mutations in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

- **Exact replay (`libcudacxx_span_as_bytes_replay`):** 32 words across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) verified against frozen SHA-256 digests in `golden.txt`.
- **Wrong-extent control (`libcudacxx_span_as_bytes_wrong_extent`):** `-DCUDA_EMU_SPANAB_FAULT_WRONG_EXTENT` substitutes element count (`4`) for byte extent (`32`) in case 0 and is caught strictly in `fixed_as_bytes_extents`.
- **Constness & wrong-extent compile controls (`libcudacxx_span_as_bytes_wrong_signatures`):** verifies exact return types and rejects `CUDA_EMU_SPANAB_FAULT_WRITABLE_CONST`, `CUDA_EMU_SPANAB_FAULT_MUTATE_AS_BYTES`, and `CUDA_EMU_SPANAB_FAULT_WRONG_BYTE_EXTENT_TYPE`.
- **Installed consumer (`libcudacxx_span_as_bytes_installed`):** installs into an isolated prefix, runs `tools/check_core.py --package`, verifies zero source-tree links/header leaks, and replays all runtime and compile controls.

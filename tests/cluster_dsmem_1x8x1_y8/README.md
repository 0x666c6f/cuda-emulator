# Portable `1x8x1` DSMEM Boundary Acceptance Fixture

Standalone CPU acceptance fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable **`1x8x1`** cluster (`x=1, y=8, z=1`, `SIZE=8`, maximum portable `y`-extent).

## What This Covers
- **First (`0`) and last (`255`) byte peer reads and writes across all 8 ranks (`256 B` dynamic shared memory):**
  1. `y8_boundary_store_1x8x1` (`576` words): peer `(y+3) % 8` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving untouched local guards.
  2. `y8_boundary_load_1x8x1` (`576` words): peer `(y+5) % 8` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and untouched local guards.
- **Wrong-peer control (`(y+1) % 8` vs `(y+5) % 8`):** Verified to fail across **all 4 schedules** with `80` mismatched words on each schedule.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 848):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `7d943dc5dcf8a08fa9c0a2d42554774bdb179890fc3c65278aef2d2d3f69bba6`) and match all `1,152` words (`4,608` bytes, including first and last byte peer routes and untouched guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU acceptance & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, with the wrong-peer control catching `80` words across all 4 schedules and a 1-bit mutated capture failing (`rc=1`).

# Portable `1x2x4` DSMEM Boundary Acceptance Fixture

Independent CPU acceptance fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable **`1x2x4`** cluster (`x=1, y=2, z=4`, `SIZE=8`, `x`-major rank `ry + 2*rz`).

## What This Covers
- **Peer-rank reads and writes across `y` and `z` at both first (`0`) and last (`255`) bytes of `256 B` dynamic shared memory:**
  1. `yz4_boundary_store_1x2x4` (`576` words): peer `(ry^1) + 2*((rz+1)%4)` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving untouched local guards.
  2. `yz4_boundary_load_1x2x4` (`576` words): peer `(ry^1) + 2*((rz+3)%4)` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and untouched local guards.
- **Wrong-peer control:** Omitting the `y` flip (`ry + 2*((rz+3)%4)`) fails with `80` mismatched words across all 8 ranks.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 823):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both repeats are identical (`gb10.txt`, SHA-256 `8aa9ffc37c6c274a2a9e41e1baa7b3480b73c7d4a1e1efbc5a7012ffc6ed4cdf`) and match all `1,152` words (`4,608` bytes, including offsets `0` and `255` and untouched guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU acceptance & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, with the wrong-peer control catching `80` words and a 1-bit mutated capture failing (`rc=1`).

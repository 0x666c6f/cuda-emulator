# Portable `2x4x1` DSMEM Boundary Acceptance Fixture

Standalone CPU acceptance fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the final uncovered portable eight-block **`2x4x1`** cluster (`x=2, y=4, z=1`, `SIZE=8`, `x`-major rank `rx + 2*ry`).

## What This Covers
- **Peer-rank reads and writes across `x` and `y` at offsets `0` and `255` in `256 B` dynamic shared memory:**
  1. `xy4_boundary_store_2x4x1` (`576` words): peer `(rx^1) + 2*((ry+1)%4)` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving intact local guards.
  2. `xy4_boundary_load_2x4x1` (`576` words): peer `(rx^1) + 2*((ry+3)%4)` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and intact local guards.
- **Wrong-peer control (`rx + 2*((ry+3)%4)` omitting the `x` flip):** Verified to fail across **all 4 schedules** with `80` mismatched words on each schedule.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 861):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `c6b213fc01a83b7d06f46666ef972833c30296555f97fcd0f988214f34c762a1`) and match all `1,152` words (`4,608` bytes, including offsets `0` and `255` and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU acceptance & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, with the wrong-peer control catching `80` words across all 4 schedules and a 1-bit mutated capture failing (`rc=1`).

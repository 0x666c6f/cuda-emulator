# Portable `1x4x2` DSMEM Boundary Acceptance Fixture

Independent CPU acceptance fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable **`1x4x2`** cluster (`x=1, y=4, z=2`, `SIZE=8`, `x`-major rank `ry + 4*rz`).

## What This Covers
- **`y`/`z` peer routing at both first (`0`) and last (`255`) valid shared-memory bytes (`256 B` dynamic shared memory):**
  1. `y4z2_boundary_store_1x4x2` (`576` words): peer `((ry+3)%4) + 4*(rz^1)` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving untouched local guards.
  2. `y4z2_boundary_load_1x4x2` (`576` words): peer `((ry+1)%4) + 4*(rz^1)` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and untouched local guards.
- **Swapped-axis peer control (`pz + 2*py` vs `py + 4*pz`):** Fails with `61` mismatched words across 6 of 8 ranks (including self-mapping on rank 6 flipping `!__isCtaShared`).

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 836):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both repeats are identical (`gb10.txt`, SHA-256 `e11e710087119512cc77aa15472d1f9160a8e0b967cb163b465b1f34ad10899b`) and match all `1,152` words (`4,608` bytes, including offsets `0` and `255` and untouched guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU acceptance & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Debug and Release, with the swapped-axis control catching `61` words and a 1-bit mutated capture failing (`rc=1`).

# Portable `1x1x6` DSMEM Boundary Acceptance Fixture

Independent six-block CPU-first relocated boundary fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable **`1x1x6`** cluster (`x=1, y=1, z=6`, `SIZE=6`, depth-six along `z`).

## What This Covers
- **Exact `Z` peer routing at first (`0`) and last (`255`) byte offsets in `256 B` dynamic shared memory:**
  1. `z6_boundary_store_1x1x6` (`432` words): peer `(z+2) % 6` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving intact local guards.
  2. `z6_boundary_load_1x1x6` (`432` words): peer `(z+5) % 6` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and intact local guards.
- **Wrong-peer control (`(z+1) % 6` vs `(z+5) % 6`):** Verified to fail across **all 4 schedules** with `60` mismatched words on each schedule.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 895):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `d59ba2782c3313950b78183ff9e34e5ee7c6d71585d33d8d64cc57fabc33c5e6`) and match all `864` words (`3,456` bytes, exact `Z` peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU-first direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `864` words (`3,456` bytes) and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, including relocated package validation (`tools/check_core.py --package`), 4-schedule wrong-peer control (`60` diffs each), and 1-bit boundary mutation rejection (`installed.py`).

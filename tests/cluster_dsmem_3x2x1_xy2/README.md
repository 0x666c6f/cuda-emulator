# Portable `3x2x1` DSMEM Boundary Acceptance Fixture

Independent six-block CPU-first relocated boundary fixture, frozen reference, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable **`3x2x1`** cluster (`x=3, y=2, z=1`, `SIZE=6`, `x`-major rank `rx + 3*ry`).

## What This Covers
- **Exact `X`/`Y` peer routing at first (`0`) and last (`255`) byte offsets in `256 B` dynamic shared memory:**
  1. `xy2_boundary_store_3x2x1` (`432` words): peer `((rx+1)%3) + 3*(ry^1)` reads peer byte `0`, writes 8 interior words (`smem[8..15]`), and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), preserving intact local guards.
  2. `xy2_boundary_load_3x2x1` (`432` words): peer `((rx+2)%3) + 3*(ry^1)` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and intact local guards.
- **Wrong-peer control (`((rx+2)%3) + 3*ry`, omitting the `y` flip):** Verified to fail across **all 4 schedules** with `60` mismatched words on each schedule.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 873):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `626ebef98a44a67add061fa447f70395e21e3c5061e1f4da329432ed3f6eefe2`) and match all `864` words (`3,456` bytes, including offsets `0` and `255` and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU-first direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `864` words (`3,456` bytes) and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, including relocated package validation (`tools/check_core.py --package`), 4-schedule wrong-peer control (`60` diffs each), and 1-bit boundary mutation rejection (`installed.py`).

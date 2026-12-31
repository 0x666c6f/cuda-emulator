# Portable Depth-Eight `1x1x8` DSMEM Boundary Fixture

Standalone CPU reference, emulator replay, and matching CUDA 13.5 `sm_121a` compile probe for the highest uncovered portable cluster shape **`1x1x8`** (`x=1, y=1, z=8`, `SIZE=8`, maximum portable `z`-depth).

## Portable Shape Reconciliation (post-#407)
- **Covered / queued:** 21 of 37 non-trivial portable cluster shapes (`2 <= SIZE <= 8`).
- **Remaining uncovered `SIZE=8` shapes:** `1x1x8` (this fixture), `1x2x4`, `1x4x2`, `1x8x1`, `2x4x1`.
- **Remaining uncovered `SIZE=6` / `SIZE=4` shapes:** `1x1x6`, `2x1x3`, `3x2x1`, `1x4x1`.

## What This Covers
- **First (`0`) and last (`255`) byte DSMEM boundaries in `256 B` dynamic shared memory:**
  1. `z8_boundary_store_1x1x8` (`576` words): peer `(z+3) % 8` reads peer byte `0`, writes 8 interior words (`smem[8..15]`) and writes a unique sender tag to peer byte `255` (`smem[63]` high byte), verifying untouched guards.
  2. `z8_boundary_load_1x1x8` (`576` words): peer `(z+5) % 8` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and untouched local guards.
- **Wrong-peer control (`(z+1) % 8` vs `(z+5) % 8`):** Fails with `80` mismatched words across all 8 ranks.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 801):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `b0849a4f1debe7fd202a98d90f5a26d3c81ab6f736362e911dbbe7b2aa994928`) and match all `1,152` words (`4,608` bytes, including byte `0` and byte `255`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU reference & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules in Release and Debug, with the wrong-peer control catching `80` words and a 1-bit mutated capture failing (`rc=1`).

# Portable Depth-Four `2x1x4` DSMEM Boundary Fixture

Standalone CPU reference, emulator replay, and matching CUDA 13.5 `sm_121a` compile probe for the unmeasured portable depth-four cluster shape **`2x1x4`** (`x=2, y=1, z=4`, `SIZE=8`, `x`-major rank `rx + 2*rz`), distinct from the six-block replays (`1x3x2`, `3x1x2`, `1x2x3`) and job 771 (`4x1x2`).

## What This Covers
- **Both exact shared-memory byte boundaries (offset `0` and offset `255` in `256 B` dynamic shared memory):**
  1. `z4_boundary_store_2x1x4` (`576` `uint32_t` words): cross-`x` and `z+1 mod 4` peer `(rx^1) + 2*((rz+1)%4)` reads peer byte `0`, writes 8 interior words (`smem[8..15]`) and writes a unique sender tag into peer byte `255` (`smem[63]` high byte), verifying untouched low 3 bytes of `smem[63]` and all other local guards.
  2. `z4_boundary_load_2x1x4` (`576` `uint32_t` words): `z+3 mod 4` peer `rx + 2*((rz+3)%4)` reads peer byte `0`, peer byte `255`, and 8 payload words (`smem[16..23]`), verifying peer identity and untouched local guards.
- **Two negative controls:**
  - Wrong-peer control (`z+2` vs `z+3`): fails with `80` mismatched words across all 8 ranks.
  - Wrong-offset control (byte `254` vs byte `255`): fails with `16` mismatched words across all 8 ranks.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 785):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `9bf4d031b0ce5450e874b1801eacc73814d4ed7cac73c24055c7b9ad8395b39a`) and match all `1,152` words (`4,608` bytes, including byte `0` and byte `255`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU reference & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Release and Debug, with the wrong-peer control catching `80` words, the wrong-offset control catching `16` words, and a 1-bit mutated capture failing (`rc=1`).

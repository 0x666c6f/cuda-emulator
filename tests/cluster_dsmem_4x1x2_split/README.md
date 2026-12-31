# Portable `4x1x2` Split-Barrier DSMEM Boundary Fixture

Standalone CPU reference, emulator replay, and matching CUDA 13.5 `sm_121a` compile probe for the uncovered portable 8-block depth-two cluster shape **`4x1x2`** (`x=4, y=1, z=2`, `SIZE=8`, `x`-major rank `rx + 4*rz`).

## What This Covers
- **Distinct portable shape & peer-rank mappings:** Separate from the three six-block shapes (`1x3x2`, `3x1x2`, `1x2x3`) and the `2x2x2` multicast probe.
- **Both existing split-barrier forms with independent local work between arrive and wait:**
  1. `split_release_4x1x2` (`576` `uint32_t` words): `__cluster_barrier_arrive()` -> independent local digest `local_work(0, rank)` -> `__cluster_barrier_wait()`, then cross-`z` peer `((rx + 3) % 4) + 4 * (rz ^ 1)` DSMEM reads of `[16..23]` and the exact last valid byte (`offset 255` in `256 B` dynamic shared memory), plus untouched local guard verification.
  2. `split_relaxed_4x1x2` (`576` `uint32_t` words): `__threadfence_cluster()` + `__cluster_barrier_arrive_relaxed()` -> `local_work(1, rank)` -> `__cluster_barrier_wait()` + `__threadfence_cluster()`, then cross-`z` peer `((rx + 1) % 4) + 4 * (rz ^ 1)` DSMEM writes to `[8..15]` and byte-`255` identity/value checks, followed by a second relaxed split barrier with `local_work(2, rank)` and full 64-word guard dump.
- **Wrong-peer control:** Flattening the `z` flip in `split_release_4x1x2` (`((rx + 3) % 4) + 4 * rz`) corrupts `query_rank` (1 word), the byte-`255` peer read (1 word), and 8 folded payload words on all 8 ranks (`80` mismatched words total), verified to fail.

## Evidence Status
- **GB10 hardware capture (`gpuq` gate job 771):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `3a700fb5eb919074d2d514466758cfbc9fcf27860ab4979a73434a2fbd239c4d`) and match all `1,152` words (`4,608` bytes, including byte `255`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **CPU reference & emulator replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words and 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) in Debug and Release, with the wrong-peer control catching `80` mismatched words and a 1-bit byte-`255` capture mutation failing (`rc=1`).

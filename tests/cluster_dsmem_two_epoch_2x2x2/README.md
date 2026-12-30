# `cluster_dsmem_two_epoch_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM two-epoch peer exchange reusing the same shared slot (`smem[8..15]` + byte `255` in `256 B` dynamic shared memory) with cluster synchronization between epochs (`EMU-CLUSTER-DSMEM-TWO-EPOCH-PEER-REUSE-01`).

- **Audit note:** `origin/main` (`a790c1f`) and queued PRs have no portable `2x2x2` two-epoch DSMEM slot-reuse fixture.
- **Two-epoch slot reuse & sentinels:**
  - Epoch 0 uses sentinel prefix `0x71000000` and byte-255 tag `(0xA1 + 13*rank) & 0xFF` across X-peers (`rank ^ 1`).
  - Epoch 1 reuses the exact same `smem[8..15]` and byte-`255` slot after `__cluster_barrier_arrive()`/`__cluster_barrier_wait()` with disjoint sentinel prefix `0x72000000` and byte-255 tag `(0x53 + 17*rank) & 0xFF` across Z-peers (`rank ^ 4`).
- **Cases (1,152 words / 4,608 bytes total):**
  - `two_epoch_store_reuse_2x2x2` (576 words): peer DSMEM stores into `smem[8..15]` + byte `255` in Epoch 0 (`rank ^ 1`), snapshot after barrier, then overwrite the same slot in Epoch 1 (`rank ^ 4`), preserving all 55 untouched guard words.
  - `two_epoch_load_reuse_2x2x2` (576 words): peer DSMEM loads from `smem[8..15]` + byte `255` in Epoch 0 (`rank ^ 1`), in-place overwrite after barrier for Epoch 1, then peer DSMEM loads from `rank ^ 4` preserving all 56 untouched guard words.
- **Negative controls:**
  - Stale-epoch control: omitting the Epoch-1 overwrite leaves stale Epoch-0 sentinels in `smem[8..15]` and byte `255`, detected across all 4 schedules (`80` diffs each; 10 words across all 8 ranks).
  - 1-bit sentinel mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1082):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `06c19160843f712d47658a0a24cdde9bf5203b92de79c2d5c9f8298ab8e2726f`) matches all `1,152` words (`4,608` bytes — exact Epoch-0 and Epoch-1 peer data, synchronized slot reuse of `smem[8..15]` and byte `255`, and untouched guard words) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the stale-epoch control (`80` diffs across all 4 schedules) and a 1-bit sentinel mutation (`installed.py`). Kept separate from the fence and plane replays.

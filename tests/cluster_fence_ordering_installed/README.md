# `cluster_fence_ordering_installed`

Standalone CPU-first relocated installed-consumer fixture and CUDA 13.5 `sm_121a` compile probe for isolated `__threadfence_cluster()` DSMEM producer-consumer ordering in a portable `4x1x1` cluster (`SIZE=4`, `EMU-CLUSTER-FENCE-ORDERING-INSTALLED-01`).

- **Audit note:** `tests/cluster_fence/` on `origin/main` (replaying retained GB10 job 550 in `tests/cluster_fence/gb10.txt`) has no relocated `_installed` consumer test, no inactive-rank guard preservation check, and no wrong-peer control.
- **Active producer-consumer vs inactive guarded ranks:** Producer rank `0` and consumer rank `2` exchange exact DSMEM data and boundary bytes (`0` and `255` in `256 B` dynamic shared memory) ordered by `__threadfence_cluster()`. Inactive ranks `{1, 3}` issue zero DSMEM accesses, are never targeted, and retain all 64 local words and guards untouched.
- **Cases (576 words / 2,304 bytes total):**
  - `fence_flag_handoff_4x1x1` (288 words): producer writes 8 payload words at `smem[8..15]` and byte `255` into consumer DSMEM, calls `__threadfence_cluster()`, and signals `smem[1]` via `atomicAdd` with zero intervening cluster barriers; consumer polls with `__threadfence_cluster()` and verifies exact payload, boundary bytes, and guards.
  - `fence_relaxed_split_4x1x1` (288 words): pairs `__threadfence_cluster()` with `__cluster_barrier_arrive_relaxed()` + `__cluster_barrier_wait()` + `__threadfence_cluster()`; consumer maps producer DSMEM to load exact boundary bytes `0` and `255` plus 8 payload words at `smem[16..23]`.
- **Negative controls:**
  - Wrong-peer control: consumer (rank `2`) maps inactive rank `1` instead of producer rank `0`, detected across all 4 schedules (`10` diffs each on rank `2`).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1076):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `38fec4f4dd4e3afcc6ff0534e2293e1f561568b795e681b021d0e84670dbdfe0`) matches all `576` words (`2,304` bytes — exact producer-consumer peer data, boundary offsets `0` and `255`, and untouched inactive ranks `{1, 3}` and guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `576` words (`2,304` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`10` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`). Kept separate from the three `2x2x2` plane replays.

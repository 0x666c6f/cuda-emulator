# `cluster_dsmem_partial_peer_xz_2x2x2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`x=2, y=2, z=2`, `SIZE=8`) thread-block cluster DSMEM with a strict 4-of-8 subset exchanging across X and Z at fixed `Y=1` (`EMU-CLUSTER-DSMEM-PARTIAL-PEER-MAP-XZ-01`).

- **Audit note:** `origin/main` has no `2x2x2` fixed-Y partial-peer DSMEM test; the separate queued `cluster_dsmem_partial_peer_2x2x2` PR uses the parity subset `{0, 3, 5, 6}` spanning both `Y=0` and `Y=1` rather than X/Z exchange at fixed Y.
- **Active vs inactive peer subset:** All 8 blocks synchronize at cluster barriers. Only the strict `Y=1` subset `{2, 3, 6, 7}` maps peers and exchanges exact boundary bytes (`0` and `255` in `256 B` dynamic shared memory) and 8-word payloads. Inactive `Y=0` peers `{0, 1, 4, 5}` issue no DSMEM accesses, are never targeted, and retain all 64 local words and boundary guards completely untouched.
- **Cases (1,152 words / 4,608 bytes total):**
  - `partial_xz_fixed_y_store_2x2x2` (576 words): active `Y=1` blocks exchange along X (`2<->3, 6<->7`), reading remote byte `0`, storing 8 payload words at `smem[8..15]` and byte `255`; inactive `Y=0` blocks `{0, 1, 4, 5}` stay untouched.
  - `partial_xz_fixed_y_load_2x2x2` (576 words): active `Y=1` blocks exchange along Z (`2<->6, 3<->7`), loading remote bytes `0` and `255` plus 8 payload words from `smem[16..23]`; inactive `Y=0` blocks `{0, 1, 4, 5}` read only local data and preserve all guards.
- **Negative controls:**
  - Wrong-peer control: active `Y=1` blocks map inactive `Y=0` peers `rx + 2*(ry ^ 1) + 4*(rz ^ 1)` (`2->4, 3->5, 6->0, 7->1`), detected across all 4 schedules (`40` diffs each; 10 words on all 4 active ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1052):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `4301d84e1d005cb2fd48540cb5bc0b1b912a533a64da33ee5c4b736d295e035e`) matches all `1,152` words (`4,608` bytes — exact active `Y=1` subset `{2, 3, 6, 7}` X/Z loads and stores, boundary offsets `0` and `255`, and untouched inactive `Y=0` subset `{0, 1, 4, 5}` guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`40` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`). Kept separate from existing partial peer map and `4x1x2` requests.

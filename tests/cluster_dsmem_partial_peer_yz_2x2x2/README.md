# `cluster_dsmem_partial_peer_yz_2x2x2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`x=2, y=2, z=2`, `SIZE=8`) thread-block cluster DSMEM with a strict 4-of-8 subset exchanging across Y and Z at fixed `X=1` (`EMU-CLUSTER-DSMEM-PARTIAL-PEER-MAP-YZ-01`).

- **Audit note:** `origin/main` has no `2x2x2` fixed-X partial-peer DSMEM test; the separate queued `cluster_dsmem_partial_peer_2x2x2` (parity subset `{0, 3, 5, 6}`) and `cluster_dsmem_partial_peer_xz_2x2x2` (fixed `Y=1` subset `{2, 3, 6, 7}`) PRs do not cover Y/Z exchange at fixed X.
- **Active vs inactive peer subset:** All 8 blocks synchronize at cluster barriers. Only the strict `X=1` subset `{1, 3, 5, 7}` maps peers and exchanges exact boundary bytes (`0` and `255` in `256 B` dynamic shared memory) and 8-word payloads. Inactive `X=0` peers `{0, 2, 4, 6}` issue no DSMEM accesses, are never targeted, and retain all 64 local words and boundary guards completely untouched.
- **Cases (1,152 words / 4,608 bytes total):**
  - `partial_yz_fixed_x_store_2x2x2` (576 words): active `X=1` blocks exchange along Y (`1<->3, 5<->7`), reading remote byte `0`, storing 8 payload words at `smem[8..15]` and byte `255`; inactive `X=0` blocks `{0, 2, 4, 6}` stay untouched.
  - `partial_yz_fixed_x_load_2x2x2` (576 words): active `X=1` blocks exchange along Z (`1<->5, 3<->7`), loading remote bytes `0` and `255` plus 8 payload words from `smem[16..23]`; inactive `X=0` blocks `{0, 2, 4, 6}` read only local data and preserve all guards.
- **Negative controls:**
  - Wrong-peer control: active `X=1` blocks map inactive `X=0` peers `rx^1 + 2*ry + 4*(rz^1)` (`1->4, 3->6, 5->0, 7->2`), detected across all 4 schedules (`40` diffs each; 10 words on all 4 active ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1061):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `5b017f2f801c170f238be9f3e14ab8ad323afdb589c66c72bd53630dd0dc50ec`) matches all `1,152` words (`4,608` bytes — exact active `X=1` subset `{1, 3, 5, 7}` Y/Z loads and stores, boundary offsets `0` and `255`, and untouched inactive `X=0` subset `{0, 2, 4, 6}` guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`40` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`). Kept separate from existing fixed-Y and parity-subset candidates.

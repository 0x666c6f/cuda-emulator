# `cluster_dsmem_partial_peer_2x2x2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`x=2, y=2, z=2`, `SIZE=8`) thread-block cluster DSMEM partial peer-subset mapping after cluster synchronization.

- **Active vs inactive peer subset:** All 8 blocks synchronize at cluster barriers, while only the strict 4-of-8 subset `{0, 3, 5, 6}` (`(rx ^ ry ^ rz) == 0`) maps peers and exchanges boundary bytes (offsets `0` and `255` in `256 B` dynamic shared memory) and 8-word payloads. Inactive peers `{1, 2, 4, 7}` issue no DSMEM accesses, are never targeted, and retain all 64 local words and guards completely untouched.
- **Cases (1,152 words / 4,608 bytes total):**
  - `partial_subset_store_2x2x2` (576 words): active subset cycles `0 -> 3 -> 5 -> 6 -> 0` for remote boundary byte `0` reads, 8-word stores at `smem[8..15]`, and byte `255` writes; inactive subset `{1, 2, 4, 7}` remains 100% untouched.
  - `partial_subset_load_2x2x2` (576 words): active subset loads boundary bytes `0` and `255` plus 8 payload words from `0 <- 6, 3 <- 0, 5 <- 3, 6 <- 5`; inactive subset `{1, 2, 4, 7}` reads only local data and preserves all guard words.
- **Negative controls:**
  - Wrong-peer control: active subset `{0, 3, 5, 6}` maps inactive peer `rank ^ 1` (`0->1, 3->2, 5->4, 6->7`) instead of its active subset peer, detected across all 4 schedules (`40` diffs each; 10 words on all 4 active ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1034):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `48f20750f079fad57713553ca85865966a36466a6395bf303277f978d1cecc9e`) matches all `1,152` words (`4,608` bytes — exact active subset `{0, 3, 5, 6}` peer routing, boundary bytes `0` and `255`, and untouched inactive subset `{1, 2, 4, 7}` guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`40` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

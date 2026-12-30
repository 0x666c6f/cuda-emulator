# `cluster_dsmem_1x7x1_y7`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `1x7x1` (`x=1, y=7, z=1`, `SIZE=7`, prime Y-extent) thread-block cluster DSMEM Y-peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (1,008 words / 4,032 bytes total):**
  - `y7_boundary_store_1x7x1` (504 words): each rank `y in [0..6]` routes along Y to peer `(y + 2) % 7`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `y7_boundary_load_1x7x1` (504 words): each rank `y in [0..6]` routes along Y to peer `(y + 4) % 7`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Wrong-peer control (`(y + 1) % 7` instead of `(y + 4) % 7`): detected across all 4 schedules (`70` diffs each; 10 words across all 7 ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 944):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `a51cf628329e1f5faeddc638f569af38b05ba92806cadbf717eaa9a7e07917b7`) and match all `1,008` words (`4,032` bytes, exact Y-peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,008` words (`4,032` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`70` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

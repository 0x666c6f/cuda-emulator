# `cluster_dsmem_1x1x7_z7`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `1x1x7` (`x=1, y=1, z=7`, `SIZE=7`, prime depth-seven) thread-block cluster DSMEM Z-peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (1,008 words / 4,032 bytes total):**
  - `z7_boundary_store_1x1x7` (504 words): each rank `z in [0..6]` routes along Z to peer `(z + 3) % 7`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `z7_boundary_load_1x1x7` (504 words): each rank `z in [0..6]` routes along Z to peer `(z + 5) % 7`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Wrong-peer control (`(z + 2) % 7` instead of `(z + 5) % 7`): detected across all 4 schedules (`70` diffs each; 10 words across all 7 ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 928):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `47caa3a317f421537d0bd502b83480368a24236b53179d59c75eea2df962cec3`) and match all `1,008` words (`4,032` bytes, exact Z-peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,008` words (`4,032` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`70` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

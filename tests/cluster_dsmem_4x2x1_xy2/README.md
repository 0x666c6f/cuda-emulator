# `cluster_dsmem_4x2x1_xy2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `4x2x1` (`x=4, y=2, z=1`, `SIZE=8`, mixed X/Y) thread-block cluster DSMEM peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (1,152 words / 4,608 bytes total):**
  - `xy2_boundary_store_4x2x1` (576 words): each block `(rx, ry, 0)` routes along mixed X/Y to peer `((rx + 1) % 4) + 4 * (ry ^ 1)`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `xy2_boundary_load_4x2x1` (576 words): each block `(rx, ry, 0)` routes along mixed X/Y to peer `((rx + 3) % 4) + 4 * (ry ^ 1)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Wrong-peer control (`((rel.x + 3) % 4) + 4 * rel.y` omitting the Y-flip): detected across all 4 schedules (`80` diffs each; 10 words across all 8 ranks).
  - Swapped-coordinate control (`peer_y + 2 * peer_x` instead of `peer_x + 4 * peer_y`): detected across all 4 schedules (`61` diffs each; 6 differing ranks with rank 1 aliasing self).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1025):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `c0cd9a193b87ef7cacd39b7b882db1a8104a4a5a1e92c9fa7d82a7e57c360efd`) and match all `1,152` words (`4,608` bytes, exact mixed X/Y peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting the wrong-peer (`80` diffs), swapped-coordinate (`61` diffs), and 1-bit boundary mutation (`installed.py`) controls.

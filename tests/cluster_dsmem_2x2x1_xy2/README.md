# `cluster_dsmem_2x2x1_xy2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x1` (`x=2, y=2, z=1`, `SIZE=4`, mixed X/Y) thread-block cluster DSMEM peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory (distinct from the existing `cluster_multicast_2x2x1_probe` multicast fixture).

- **Cases (576 words / 2,304 bytes total):**
  - `xy2_boundary_store_2x2x1` (288 words): each block `(rx, ry, 0)` routes along X to peer `(rx ^ 1) + 2 * ry`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `xy2_boundary_load_2x2x1` (288 words): each block `(rx, ry, 0)` routes along Y to peer `rx + 2 * (ry ^ 1)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Swapped-coordinate (X/Y) control (`(rel.x ^ 1) + 2 * rel.y` instead of `rel.x + 2 * (rel.y ^ 1)`): detected across all 4 schedules (`40` diffs each; 10 words across all 4 ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1006):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `4fc83c9c65c9582f14fa9825b451d4544a32d3d74f79372f6b5dfe8f41116db4`) and match all `576` words (`2,304` bytes, exact mixed X/Y peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `576` words (`2,304` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the swapped-coordinate (X/Y) control (`40` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

# `cluster_dsmem_2x3x1_xy3`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x3x1` (`x=2, y=3, z=1`, `SIZE=6`) thread-block cluster DSMEM Y-peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (864 words / 3,456 bytes total):**
  - `xy3_boundary_store_2x3x1` (432 words): each block `(rx, ry, 0)` routes along Y to peer `rx + 2 * ((ry + 1) % 3)`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `xy3_boundary_load_2x3x1` (432 words): each block `(rx, ry, 0)` routes along Y to peer `rx + 2 * ((ry + 2) % 3)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Swapped-X/Y rank control (`peer_y + 3 * rel.x` instead of `rel.x + 2 * peer_y`): detected across all 4 schedules (`41` diffs each; ranks `0, 4, 5` differ by 10 words and rank `3` differs by 11 words because swapped rank `3` aliases self).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 913):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `1e3e00d5a85538602040dc525bf7d9e6284ecef1af898f3733d4ec1d953670ea`) and match all `864` words (`3,456` bytes, exact Y-peer routing, offsets `0` and `255`, and untouched guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `864` words (`3,456` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the swapped-X/Y control (`41` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

# `cluster_dsmem_1x2x2_yz2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `1x2x2` (`x=1, y=2, z=2`, `SIZE=4`, mixed Y/Z) thread-block cluster DSMEM peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (576 words / 2,304 bytes total):**
  - `yz2_boundary_store_1x2x2` (288 words): each block `(0, ry, rz)` routes along Y to peer `(ry ^ 1) + 2 * rz`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `yz2_boundary_load_1x2x2` (288 words): each block `(0, ry, rz)` routes along Z to peer `ry + 2 * (rz ^ 1)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Swapped-Y/Z control (`(rel.y ^ 1) + 2 * rel.z` instead of `rel.y + 2 * (rel.z ^ 1)`): detected across all 4 schedules (`40` diffs each; 10 words across all 4 ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 957):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `09a25d6330725689554216adf7b675222dd1e3a406e45c52ac1bdc42b9428475`) and match all `576` words (`2,304` bytes, exact mixed Y/Z peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `576` words (`2,304` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the swapped-Y/Z control (`40` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

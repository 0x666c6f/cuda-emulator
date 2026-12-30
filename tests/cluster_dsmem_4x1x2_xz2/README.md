# `cluster_dsmem_4x1x2_xz2`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `4x1x2` (`x=4, y=1, z=2`, `SIZE=8`, mixed X/Z) thread-block cluster DSMEM peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory (`EMU-CLUSTER-DSMEM-4X1X2-01`).

- **Audit note:** `origin/main` has no `4x1x2` cluster DSMEM test; open PR #406 (`test/cluster-dsmem-4x1x2-split`, unmerged) tests split barriers at byte `255` only and does not cover mixed X/Z peer load/store at both boundary offsets `0` and `255`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `xz2_boundary_store_4x1x2` (576 words): each block `(rx, 0, rz)` routes across X and Z to peer `((rx + 1) & 3) + 4 * (rz ^ 1)`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and verifies all untouched local guards remain intact.
  - `xz2_boundary_load_4x1x2` (576 words): each block `(rx, 0, rz)` routes across X and Z to peer `((rx + 3) & 3) + 4 * (rz ^ 1)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Wrong-coordinate control (dropping the Z flip: `((rx + 3) & 3) + 4 * rz` instead of `((rx + 3) & 3) + 4 * (rz ^ 1)`): detected across all 4 schedules (`80` diffs each; 10 words across all 8 ranks).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1044):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `534ef86f4739c04206d2dfb10b06cced65aca731eda8b1fd358a4a0ab886498f`) matches all `1,152` words (`4,608` bytes — exact mixed X/Z peer loads/stores, boundary offsets `0` and `255`, and intact local guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-coordinate control (`80` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`). Kept separate from PR #406 (`test/cluster-dsmem-4x1x2-split`).

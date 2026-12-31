# `cluster_dsmem_2x1x3_xz3`

Standalone CPU-first acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x1x3` (`x=2, y=1, z=3`, `SIZE=6`, mixed X/Z) thread-block cluster DSMEM peer routing and boundary reads/writes at byte offsets `0` and `255` in `256 B` dynamic shared memory.

- **Cases (864 words / 3,456 bytes total):**
  - `xz3_boundary_store_2x1x3` (432 words): each block `(rx, 0, rz)` routes along Z to peer `rx + 2 * ((rz + 1) % 3)`, reads peer byte `0`, stores 8 payload words at `smem[8..15]` and byte `255`, and preserves all untouched guard words.
  - `xz3_boundary_load_2x1x3` (432 words): each block `(rx, 0, rz)` routes along Z to peer `rx + 2 * ((rz + 2) % 3)`, reads peer byte `0`, peer byte `255`, and 8 payload words from `smem[16..23]`, and verifies all 56 remaining local guard words remain untouched.
- **Negative controls:**
  - Swapped-X/Z rank control (`peer_z + 3 * rel.x` instead of `rel.x + 2 * peer_z`): detected across all 4 schedules (`41` diffs each; ranks `0, 4, 5` differ by 10 words and rank `3` differs by 11 words because swapped rank `3` aliases self).
  - 1-bit boundary mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 974):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) twice in one bounded nonexclusive Spark A gate job; both runs are identical (`gb10.txt`, SHA-256 `bdf6029ba661364f832b75eed1c8991ad3bbb66319486caa43758de623dae224`) and match all `864` words (`3,456` bytes, exact mixed X/Z peer routing, offsets `0` and `255`, and intact guards) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `864` words (`3,456` bytes) and 4 schedules in Release and Debug (`tools/check_core.py` and `--package` PASS), rejecting both the swapped-X/Z control (`41` diffs across all 4 schedules) and a 1-bit boundary mutation (`installed.py`).

# `cluster_dsmem_packed8_byte3_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM byte-width (`uint8_t`) peer stores and loads at byte offset `3` (highest byte of `smem[0]` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED8-LAST-BYTE-01`).

- **Audit note:** `origin/main` (`5139c13`) and queued PRs have no isolated portable `2x2x2` byte-width peer exchange fixture targeting byte offset `3` of `smem[0]` with the three preserved neighbor bytes (`bytes 0, 1, 2`) used as intact guards. Kept separate from the pending first-byte and upper-halfword fixtures.
- **Byte offset 3 & three preserved neighbor bytes (`256 B` dynamic shared memory):**
  - Exchanged byte `smem8[3]` (`byte 3`, highest byte of `smem[0]`).
  - Three preserved intra-word neighbor guards `smem8[0]`, `smem8[1]`, `smem8[2]` (`bytes 0, 1, 2` of `smem[0]`, all non-zero), next-word guard `smem[1]`, and far-end byte guard `smem8[255]`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed8_byte3_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer neighbor guards `bytes 0..2`, far-end guard `byte 255`, and `smem[1]`, stores an exact `uint8_t` byte at `smem8[3]` and 8 exact `uint8_t` bytes at `smem8[32..39]` (`smem[8..9]`), preserving `bytes 0..2` of `smem[0]` and all other guard words.
  - `packed8_byte3_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem8[3]` alongside untouched neighbor guards `bytes 0..2`, far-end guard `byte 255`, and 8 exact `uint8_t` bytes from `smem8[64..71]` (`smem[16..17]`), preserving all 62 remaining local words.
- **Negative controls:**
  - Whole-word-write control: a 32-bit store to `smem[0]` clobbers the three preserved neighbor bytes (`bytes 0, 1, 2`) on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-peer control: targeting `(rank + 2) & 7` instead of `(rank + 1) & 7` mismatches `__cluster_query_shared_rank` and `smem8[3]` on all 8 ranks, detected across all 4 schedules (`16` diffs each).
  - 1-bit byte-3 mutation control: flipping 1 bit in `smem8[3]` of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1135):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `1c147a4c3117b1b7d2dc39d76700870fed47644215242581428ed41895fc9756`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the whole-word (`8` diffs), wrong-peer (`16` diffs), and 1-bit byte-3 mutation controls (`installed.py`).

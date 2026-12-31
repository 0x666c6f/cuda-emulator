# `cluster_dsmem_packed8_first_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM byte-width (`uint8_t`) peer stores and loads at the first byte (`offset 0` of `smem[0]` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED8-FIRST-WORD-01`).

- **Audit note:** `origin/main` (`5139c13`) and queued PRs have no isolated portable `2x2x2` byte-width peer exchange fixture targeting byte `0` of `smem[0]` with the other three bytes (`bytes 1, 2, 3`) of `smem[0]` used as intact guards. Kept separate from aligned 16-, 32-, and 64-bit submissions.
- **First byte & intra-word guards (`256 B` dynamic shared memory):**
  - First byte `smem8[0]` (`byte 0`, lowest byte of `smem[0]`).
  - Untouched intra-word guards `smem8[1]`, `smem8[2]`, `smem8[3]` (`bytes 1, 2, 3` of `smem[0]`, all non-zero), next-word guard `smem[1]`, and far-end byte guard `smem8[255]`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed8_first_word_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer intra-word guards `bytes 1..3`, far-end guard `byte 255`, and `smem[1]`, stores an exact `uint8_t` byte at `smem8[0]` and 8 exact `uint8_t` bytes at `smem8[32..39]` (`smem[8..9]`), preserving `bytes 1..3` of `smem[0]` and all other guard words.
  - `packed8_first_word_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem8[0]` alongside untouched intra-word guards `bytes 1..3`, far-end guard `byte 255`, and 8 exact `uint8_t` bytes from `smem8[64..71]` (`smem[16..17]`), preserving all 62 remaining local words.
- **Negative controls:**
  - Whole-word control: a 32-bit store at byte offset `0` clobbers the other three guard bytes (`bytes 1, 2, 3`) of `smem[0]` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-peer control: targeting `(rank + 2) & 7` instead of `(rank + 1) & 7` mismatches `__cluster_query_shared_rank` and `smem8[0]` on all 8 ranks, detected across all 4 schedules (`16` diffs each).
  - 1-bit byte mutation control: flipping 1 bit in `smem8[0]` of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1127):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `45d582d9e6f82fa26db4e1f881fa7e87e4cfeb29ada0ad40f0128da11c0c8259`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the whole-word (`8` diffs), wrong-peer (`16` diffs), and 1-bit byte mutation controls (`installed.py`).

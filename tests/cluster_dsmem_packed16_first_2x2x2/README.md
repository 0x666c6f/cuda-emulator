# `cluster_dsmem_packed16_first_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM aligned 16-bit (`uint16_t`) peer stores and loads at the first aligned 16-bit halfword (`bytes 0..1` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED16-FIRST-WORD-01`).

- **Audit note:** `origin/main` (`f329999`) and queued PRs have no isolated portable `2x2x2` aligned 16-bit peer exchange fixture targeting the first aligned 16-bit halfword (`bytes 0..1`) with the neighboring halfword (`bytes 2..3`) used as an intact guard. Kept separate from 32-bit and 64-bit submissions.
- **First aligned 16-bit halfword & neighboring guard (`256 B` dynamic shared memory):**
  - First aligned 16-bit halfword `smem16[0]` (`bytes 0..1`, lower half of `smem[0]`).
  - Untouched neighboring halfword guard `smem16[1]` (`bytes 2..3`, upper half of `smem[0]`), next-word guard `smem[1]` (`bytes 4..7`), and far-end halfword guard `smem16[127]` (`bytes 254..255`).
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed16_first_word_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer neighboring halfword guard `smem16[1]`, far-end guard `smem16[127]`, and `smem[1]`, stores an exact `uint16_t` halfword at `smem16[0]` (`bytes 0..1`) and 8 aligned `uint16_t` halfwords at `smem16[16..23]` (`smem[8..11]`), preserving `smem16[1]` and all other guard words.
  - `packed16_first_word_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem16[0]` alongside untouched neighboring guard `smem16[1]`, far-end guard `smem16[127]`, and 8 aligned `uint16_t` halfwords from `smem16[32..39]` (`smem[16..19]`), preserving all 60 remaining local words.
- **Negative controls:**
  - Whole-word control: a 32-bit store at byte offset `0` clobbers the neighboring guard halfword `smem16[1]` (`bytes 2..3`) on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-peer control: targeting `(rank + 2) & 7` instead of `(rank + 1) & 7` mismatches `__cluster_query_shared_rank` and `smem16[0]` on all 8 ranks, detected across all 4 schedules (`16` diffs each).
  - 1-bit halfword mutation control: flipping 1 bit in `smem16[0]` of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1124):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `9335c8e62b05ee4b8e2a100940a3778391f8f437f37bdb29bcd231e8f5358a4a`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the whole-word (`8` diffs), wrong-peer (`16` diffs), and 1-bit halfword mutation controls (`installed.py`).

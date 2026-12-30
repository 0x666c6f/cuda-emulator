# `cluster_dsmem_packed64_first_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM aligned 64-bit (`uint64_t`) peer stores and loads at the first aligned 64-bit word (`bytes 0..7` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED64-FIRST-WORD-01`).

- **Audit note:** `origin/main` (`f329999`) and queued PRs have no isolated portable `2x2x2` aligned 64-bit peer exchange fixture targeting the first aligned 64-bit word (`bytes 0..7`) with both half-width and wrong-peer controls. Kept separate from 32-bit and last-word 64-bit submissions.
- **Aligned 64-bit first word & neighboring guards (`256 B` dynamic shared memory):**
  - First aligned 64-bit word `smem64[0]` (`bytes 0..7`, `smem[0]` low 32-bit word and `smem[1]` high 32-bit word).
  - Untouched adjacent guard `smem64[1]` (`bytes 8..15`, `smem[2..3]`) and last-qword guard `smem64[31]` (`bytes 248..255`, `smem[62..63]`), plus all remaining guard words.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed64_first_word_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer adjacent guard `smem64[1]`, stores an exact `uint64_t` word at `smem64[0]` (`bytes 0..7`, updating both `smem[0]` and `smem[1]`) and 4 exact `uint64_t` words at `smem64[4..7]` (`smem[8..15]`), preserving all neighboring guard words.
  - `packed64_first_word_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem64[0]` (`lo32`, `hi32`), peer adjacent guard `smem64[1]` (`lo32`, `hi32`), and 4 exact `uint64_t` words from `smem64[8..11]` (`smem[16..23]`), preserving all 54 remaining local words including `smem[62..63]`.
- **Negative controls:**
  - Half-width control: a 32-bit store at byte offset `0` leaves the upper 32 bits (`bytes 4..7`, `smem[1]`) of `smem64[0]` stale on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-peer control: targeting `(rank + 2) & 7` instead of `(rank + 1) & 7` mismatches `__cluster_query_shared_rank` and both words (`lo32`, `hi32`) of `smem64[0]` on all 8 ranks, detected across all 4 schedules (`24` diffs each).
  - 1-bit high-word mutation control: flipping 1 bit in `hi32(smem64[0])` (`smem[1]`) of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1123):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `500be321beb972df192dd79f34c336c9b9a33d74d9acba14607f46fd3a7424d9`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the half-width (`8` diffs), wrong-peer (`24` diffs), and 1-bit high-word mutation controls (`installed.py`).

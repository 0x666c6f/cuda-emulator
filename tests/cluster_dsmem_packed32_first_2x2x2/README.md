# `cluster_dsmem_packed32_first_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM first aligned 32-bit word (`smem[0]`, `bytes 0..3` in `256 B` dynamic shared memory) peer stores and loads (`EMU-CLUSTER-DSMEM-PACKED32-FIRST-WORD-01`).

- **Audit note:** `origin/main` (`96f8353`) has no `2x2x2` first aligned 32-bit word peer exchange fixture; the separate queued `cluster_dsmem_packed32_2x2x2` PR writes only the last word `smem[63]` with a half-width control.
- **First aligned 32-bit word & neighboring guards (`256 B` dynamic shared memory):**
  - First aligned 32-bit word `smem[0]` (`bytes 0..3`) with untouched neighboring guard `smem[1]` (`bytes 4..7`).
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed32_first_word_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer `smem[1]` and `smem[63]`, stores an exact `uint32_t` word into peer `smem[0]` (`bytes 0..3`) and 8 exact `uint32_t` words at `smem[8..15]`, preserving neighboring guard `smem[1]` and all other guard words.
  - `packed32_first_word_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem[0]` and `smem[1]` plus 8 exact `uint32_t` words from `smem[16..23]`, preserving all 56 remaining guard words.
- **Negative controls:**
  - Wrong-peer control: mapping `(rank + 5) & 7` instead of `(rank + 7) & 7` corrupts `query_rank`, `peer_w0`, `peer_w1`, and 8 payload words on all 8 ranks, detected across all 4 schedules (`88` diffs each).
  - 1-bit word mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1116):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `1c3d2818e183dd0a03358d4d2e45b05bdad5c9254c64aba7df46ab4b1dac32d2`) matches all `1,152` words (`4,608` bytes — exact first aligned 32-bit word `smem[0]` peer stores/loads, 8-word slots, and untouched neighboring guard `smem[1]`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-peer control (`88` diffs across all 4 schedules) and a 1-bit word mutation (`installed.py`). Kept separate from the last-word PR.

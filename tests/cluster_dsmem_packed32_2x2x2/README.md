# `cluster_dsmem_packed32_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM aligned 32-bit (`uint32_t`) peer stores and loads at the last aligned 32-bit word (`smem[63]`, `bytes 252..255` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED32-BOUNDARY-01`).

- **Audit note:** `origin/main` (`a345977`) and queued PRs have no isolated portable `2x2x2` aligned 32-bit peer exchange fixture at the last aligned 32-bit word with a half-width control.
- **Aligned 32-bit boundary & neighboring guards (`256 B` dynamic shared memory):**
  - Last aligned 32-bit word `smem[63]` (`bytes 252..255`) with untouched neighboring guard `smem[62]` (`bytes 248..251`).
  - First aligned 32-bit word `smem[0]` (`bytes 0..3`) with untouched neighboring guard `smem[1]` (`bytes 4..7`).
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed32_boundary_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer `smem[0]` and `smem[62]`, stores 8 exact `uint32_t` words at `smem[8..15]` and an exact `uint32_t` word at `smem[63]`, preserving all neighboring guard words.
  - `packed32_boundary_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem[0]` and `smem[63]` plus 8 exact `uint32_t` words from `smem[16..23]`, preserving all 56 remaining guard words.
- **Negative controls:**
  - Half-width control: a 16-bit store at byte offset `252` leaves the upper 16 bits (`bytes 254..255`) of `smem[63]` stale on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit word mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1109):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `657dcef30ebdd09131386bad41715ef55141f5a804bbf50a9b83ef1aa6c30072`) matches all `1,152` words (`4,608` bytes — exact aligned 32-bit peer stores/loads at last aligned 32-bit word `smem[63]` (`bytes 252..255`) and `smem[0]`, 8-word slots, and untouched neighboring guards `smem[1]` and `smem[62]`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the half-width control (`8` diffs across all 4 schedules) and a 1-bit word mutation (`installed.py`). Kept separate from 8-, 16-, and 64-bit submissions.

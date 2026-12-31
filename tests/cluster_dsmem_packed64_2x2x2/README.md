# `cluster_dsmem_packed64_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM aligned 64-bit (`uint64_t`) peer stores and loads at the last full 64-bit word (`bytes 248..255` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED64-BOUNDARY-01`).

- **Audit note:** `origin/main` (`1f6764e`) and queued PRs have no isolated portable `2x2x2` aligned 64-bit peer exchange fixture at the last full 64-bit word with a half-width control.
- **Aligned 64-bit boundary & neighboring guards (`256 B` dynamic shared memory):**
  - Last full 64-bit word `smem64[31]` (`bytes 248..255`, `smem[62..63]`) with untouched neighboring guard `smem64[30]` (`bytes 240..247`, `smem[60..61]`).
  - First full 64-bit word `smem64[0]` (`bytes 0..7`, `smem[0..1]`) with untouched neighboring guard `smem64[1]` (`bytes 8..15`, `smem[2..3]`).
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed64_boundary_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer `smem64[0]`, stores 4 exact `uint64_t` words at `smem64[4..7]` (`smem[8..15]`) and an exact `uint64_t` word at `smem64[31]` (`bytes 248..255`), preserving all neighboring guard words.
  - `packed64_boundary_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem64[31]` (`lo32`, `hi32`) and 4 exact `uint64_t` words from `smem64[8..11]` (`smem[16..23]`), preserving all 56 remaining guard words.
- **Negative controls:**
  - Half-width control: a 32-bit store at byte offset `248` leaves the upper 32 bits (`bytes 252..255`) of `smem64[31]` stale on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit qword mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1104):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `697a1c26a983dc39ce207fcd83e15efa199bdb27e5fa1647b400648082cf484d`) matches all `1,152` words (`4,608` bytes — exact aligned 64-bit peer stores/loads at last full 64-bit word `bytes 248..255` and `bytes 0..7`, 4-qword slots, and untouched neighboring guards `smem64[1]` and `smem64[30]`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the half-width control (`8` diffs across all 4 schedules) and a 1-bit qword mutation (`installed.py`). Kept separate from byte and 16-bit submissions.

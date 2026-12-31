# `cluster_dsmem_packed8_byte1_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM byte-width (`uint8_t`) peer stores and loads at byte offset `1` (middle byte of `smem[0]` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED8-MIDDLE-BYTE-ISOLATION-01`).

- **Audit note:** `origin/main` (`5139c13`) and queued PRs have no isolated portable `2x2x2` byte-width peer exchange fixture targeting byte offset `1` of `smem[0]` with all adjacent bytes (`bytes 0, 2, 3`) preserved intact. Kept separate from the pending first-byte, last-byte, and halfword submissions.
- **Byte offset 1 & preserved adjacent bytes (`256 B` dynamic shared memory):**
  - Exchanged middle byte `smem8[1]` (`byte 1` of `smem[0]`).
  - Preserved adjacent intra-word guards `smem8[0]`, `smem8[2]`, `smem8[3]` (`bytes 0, 2, 3` of `smem[0]`, all non-zero), next-word guard `smem[1]`, and far-end byte guard `smem8[255]`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed8_byte1_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer adjacent guards `bytes 0, 2, 3`, far-end guard `byte 255`, and `smem[1]`, stores an exact `uint8_t` byte at `smem8[1]` and 8 exact `uint8_t` bytes at `smem8[32..39]` (`smem[8..9]`), preserving `bytes 0, 2, 3` of `smem[0]` and all other guard words.
  - `packed8_byte1_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem8[1]` alongside preserved adjacent guards `bytes 0, 2, 3`, far-end guard `byte 255`, and 8 exact `uint8_t` bytes from `smem8[64..71]` (`smem[16..17]`), preserving all 62 remaining local words.
- **Negative controls:**
  - Whole-word write control: a 32-bit store to `smem[0]` clobbers adjacent guard bytes `0, 2, 3` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-offset control: storing to byte offset `2` instead of `1` leaves `byte 1` stale and clobbers adjacent guard `byte 2` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit byte-1 mutation control: flipping 1 bit in `smem8[1]` of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1137):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `9f5f73ffda78629589f1a2be637c3499f87d3e47670865ec69e4a95a08e72869`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the whole-word (`8` diffs), wrong-offset (`8` diffs), and 1-bit byte-1 mutation controls (`installed.py`).

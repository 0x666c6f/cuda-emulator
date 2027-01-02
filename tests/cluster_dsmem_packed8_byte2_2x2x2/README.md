# `cluster_dsmem_packed8_byte2_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM byte-width (`uint8_t`) peer stores and loads at byte offset `2` (`smem8[2]` of `smem[0]` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED8-OFFSET2-ISOLATION-01`).

- **Audit note:** `origin/main` (`8ec45ae`) and queued PRs have no isolated portable `2x2x2` byte-width peer exchange fixture targeting byte offset `2` of `smem[0]` with all three adjacent bytes (`bytes 0, 1, 3`) preserved intact and a halfword-write control. Kept separate from the pending byte-one, byte-three, and halfword submissions.
- **Byte offset 2 & preserved adjacent bytes (`256 B` dynamic shared memory):**
  - Exchanged byte `smem8[2]` (`byte 2` of `smem[0]`).
  - Preserved adjacent intra-word guards `smem8[0]`, `smem8[1]`, `smem8[3]` (`bytes 0, 1, 3` of `smem[0]`, all non-zero), next-word guard `smem[1]`, and far-end byte guard `smem8[255]`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed8_byte2_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer adjacent guards `bytes 0, 1, 3`, far-end guard `byte 255`, and `smem[1]`, stores an exact `uint8_t` byte at `smem8[2]` and 8 exact `uint8_t` bytes at `smem8[32..39]` (`smem[8..9]`), preserving `bytes 0, 1, 3` of `smem[0]` and all other guard words.
  - `packed8_byte2_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer `smem8[2]` alongside preserved adjacent guards `bytes 0, 1, 3`, far-end guard `byte 255`, and 8 exact `uint8_t` bytes from `smem8[64..71]` (`smem[16..17]`), preserving all 62 remaining local words.
- **Negative controls:**
  - Halfword-write control: a 16-bit (`uint16_t`) store at byte offset `2` clobbers adjacent guard `byte 3` (`0xEE -> 0x00`) on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - Wrong-offset control: storing to byte offset `1` instead of `2` leaves `byte 2` stale and clobbers adjacent guard `byte 1` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit byte-2 mutation control: flipping 1 bit in `smem8[2]` of rank 0 is rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1143):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `ff2522b2fdca3b24b6c197aea2e022ad3d7368e57a7b4f72f3ab8788a249596b`) matches all `1,152` words (`4,608` bytes) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting the halfword-write (`8` diffs), wrong-offset (`8` diffs), and 1-bit byte-2 mutation controls (`installed.py`).

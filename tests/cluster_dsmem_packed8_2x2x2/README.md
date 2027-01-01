# `cluster_dsmem_packed8_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM byte-width (`uint8_t`) peer stores and loads at the last in-range byte (`offset 255` in `256 B` dynamic shared memory, `EMU-CLUSTER-DSMEM-PACKED8-BOUNDARY-01`).

- **Audit note:** `origin/main` (`5923dbc`) and queued PRs have no isolated portable `2x2x2` byte-width peer store/load fixture at the last in-range byte with a wrong-width control.
- **Byte-width boundary & adjacent-byte guards (`256 B` dynamic shared memory):**
  - Last in-range byte at offset `255` (highest byte of `smem[63]`) with untouched adjacent guards at bytes `252, 253, 254`.
  - First in-range byte at offset `0` (lowest byte of `smem[0]`) with untouched adjacent guards at bytes `1, 2, 3`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed8_boundary_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer bytes `0` and `254`, stores 8 exact `uint8_t` bytes at `smem[8..9]` and an exact `uint8_t` byte at offset `255`, preserving adjacent guard byte `254` and all other guard words.
  - `packed8_boundary_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer bytes `0`, `254`, and `255` plus 8 `uint8_t` bytes from `smem[16..17]`, preserving all 62 remaining guard words.
- **Negative controls:**
  - Wrong-width control: a 16-bit store at byte offset `254` clobbers adjacent guard byte `254` with `0x00` while writing byte `255` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit byte mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1097):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `862d41f6feb70d8dca8e76884f7128fcc50c9085583eaf2e2a935b9f44297028`) matches all `1,152` words (`4,608` bytes — exact byte-width `uint8_t` stores/loads at last in-range byte `255` and offset `0`, 8-byte slots, and untouched adjacent guards `1..3` and `252..254`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-width control (`8` diffs across all 4 schedules) and a 1-bit byte mutation (`installed.py`). Kept separate from packed-16 and two-epoch submissions.

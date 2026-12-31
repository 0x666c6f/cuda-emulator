# `cluster_dsmem_packed16_2x2x2`

Standalone CPU-first relocated acceptance fixture and CUDA 13.5 `sm_121a` compile probe for portable `2x2x2` (`SIZE=8`) thread-block cluster DSMEM aligned 16-bit (`uint16_t`) near-boundary peer loads and stores (`EMU-CLUSTER-DSMEM-PACKED16-BOUNDARY-01`).

- **Audit note:** `origin/main` (`a790c1f`) and queued PRs have no installed portable `2x2x2` aligned 16-bit near-boundary DSMEM peer load/store fixture.
- **Aligned 16-bit near-boundary offsets & adjacent-byte guards (256 B dynamic shared memory):**
  - Low near-boundary halfword at byte offsets `2..3` (upper half of `smem[0]`) with untouched adjacent guard at bytes `0..1`.
  - High near-boundary halfword at byte offsets `252..253` (lower half of `smem[63]`) with untouched adjacent guard at bytes `254..255`.
- **Cases (1,152 words / 4,608 bytes total):**
  - `packed16_boundary_store_2x2x2` (576 words): each rank maps `(rank + 1) & 7`, reads peer byte offsets `2..3`, stores 8 aligned `uint16_t` halfwords at `smem[8..11]` and an exact halfword at byte offsets `252..253`, preserving adjacent guards (`0..1`, `254..255`) and all other guard words.
  - `packed16_boundary_load_2x2x2` (576 words): each rank maps `(rank + 7) & 7`, loads peer halfwords at byte offsets `2..3` and `252..253` plus 8 aligned `uint16_t` halfwords from `smem[16..19]`, preserving all 60 remaining guard words.
- **Negative controls:**
  - Wrong-width control: a 32-bit store at byte offset `252` clobbers the adjacent guard bytes `254..255` on all 8 ranks, detected across all 4 schedules (`8` diffs each).
  - 1-bit halfword mutation control: rejected (`rc != 0`) by the relocated installed consumer (`installed.py`).
- **GB10 hardware capture (`gpuq` gate job 1087):** Ran `probe.cu` (CUDA 13.5 `sm_121a`) on Spark A in a bounded nonexclusive gate job; `gb10.txt` (SHA-256 `9cd19f93347a2b9edfd8ef995774904f41ab0c8d03e6a166afd17ae31ddcb020`) matches all `1,152` words (`4,608` bytes — exact aligned 16-bit near-boundary halfwords at offsets `2..3` and `252..253`, 8-halfword slots, and untouched adjacent-byte guards `0..1` and `254..255`) of unchanged `frozen_ref.txt` bit-for-bit with `0` differences.
- **Direct & relocated installed replay:** Verified bit-exact against both `frozen_ref.txt` and `gb10.txt` across all `1,152` words (`4,608` bytes) and 4 schedules (`tools/check_core.py` and `--package` PASS), rejecting both the wrong-width control (`8` diffs across all 4 schedules) and a 1-bit halfword mutation (`installed.py`). Kept separate from two-epoch and plane replays.

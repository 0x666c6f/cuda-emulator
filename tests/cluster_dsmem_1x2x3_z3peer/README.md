# Portable Depth-Three `1x2x3` DSMEM Boundary Peer-Rank Fixture (`cluster_dsmem_1x2x3_z3peer`)

Standalone CPU reference (`frozen_ref.txt`), emulator replay (`check.cpp`), and CUDA 13.5 `sm_121a` compile probe (`probe.cu`) for the uncovered portable depth-three `1x2x3` (`x = 1, y = 2, z = 3`, distinct from `1x3x2` and `3x1x2`) DSMEM boundary peer-rank reads and writes.

Existing `#371` refresh (`1x3x2`), `3x1x2`, and `#365` (`2x2x2`) submissions are kept separate and untouched.

## What it checks (864 `uint32_t` words = 3,456 bytes across 2 launches)

- **`z3peer_store_1x2x3` (432 words):** Each block `(0, ry, rz)` maps cyclic `z+1`, flipped-`y` peer `(ry ^ 1) + 2 * ((rz + 1) % 3)` (`0->3, 1->2, 2->5, 3->4, 4->1, 5->0`) at both the base and the **last valid byte** (`byte 255` = high byte of `smem[63]`), verifies peer identity (`__cluster_query_shared_rank`, `__isClusterShared == 1`, `__isCtaShared == 0`, round-trip on byte 255), stores 8 unique words into `[8..15]` plus a marker byte at byte `255`, and preserves all untouched guard words.
- **`z3peer_load_1x2x3` (432 words):** Each block maps cyclic `z+2`, same-`y` peer `ry + 2 * ((rz + 2) % 3)` (`0->4, 1->5, 2->0, 3->1, 4->2, 5->3`), checks peer identity, loads 8 words from `[16..23]`, and preserves 56 untouched guard words per block.
- **Wrong-rank control:** Shifting `z` by `+2` instead of `+1` in `z3peer_store_1x2x3` corrupts `query_rank`, all 8 stored payload words, and the last-byte word `smem[63]` on every block (60 mismatched words across all 6 blocks).

## CUDA 13.5 `sm_121a` Compile Check

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a tests/cluster_dsmem_1x2x3_z3peer/probe.cu -o cluster_dsmem_1x2x3_z3peer_probe
```

## Retained GB10 Capture (`gb10.txt`, Spark A `gpuq` gate job 738)

- **Runs:** 2 consecutive identical runs of `probe.cu` compiled with CUDA 13.5.79 (`nvcc -std=c++17 -O2 -arch=sm_121a`) on Spark A (`NVIDIA GB10`, CC 12.1), nonexclusive `--class gate` job 738.
- **Exact parity:** **864/864 words (3,456 bytes) BIT-EXACT** against unchanged `frozen_ref.txt` (both SHA-256 `ba1713ef030718336bb1ed91a2333f7e4b358ceef6e29c488b49b66288c3861e`) and Release/Debug emulator replays across 4 schedules (8 launches, 3,456 words), with **0 differences**.
- **Controls:** Wrong-rank control (`z + 2` vs `z + 1`) catches 60 mismatched words across all 6 blocks (including last valid byte `255` in `smem[63]`); a live 1-bit mutated `gb10.txt` fails (`rc=1`).

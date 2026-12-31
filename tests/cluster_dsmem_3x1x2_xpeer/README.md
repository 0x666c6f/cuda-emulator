# Portable Six-Block `3x1x2` Non-Multicast DSMEM Peer-Rank Fixture (`cluster_dsmem_3x1x2_xpeer`)

Standalone CPU reference (`frozen_ref.txt`), emulator replay (`check.cpp`), and CUDA 13.5 `sm_121a` compile probe (`probe.cu`) for the uncovered portable six-block `3x1x2` (`x = 3, y = 1, z = 2`, distinct axis order from `1x3x2`) non-multicast DSMEM peer-rank reads and writes.

Job 697 (`1x3x2`) and `#365` (`2x2x2`) are kept untouched.

## What it checks (864 `uint32_t` words = 3,456 bytes across 2 launches)

- **`xpeer_store_3x1x2` (432 words):** Each block `(rx, 0, rz)` maps shifted-`x`, opposite-`z` peer `((rx + 1) % 3) + 3 * (rz ^ 1)` (`0->4, 1->5, 2->3, 3->1, 4->2, 5->0`) via `__cluster_map_shared_rank`, checks peer identity (`__cluster_query_shared_rank`, `__isClusterShared == 1`, `__isCtaShared == 0`, round-trip), stores 8 unique words into `[8..15]`, and preserves 56 untouched guard/source words per block.
- **`xpeer_load_3x1x2` (432 words):** Each block maps `((rx + 2) % 3) + 3 * (rz ^ 1)` (`0->5, 1->3, 2->4, 3->2, 4->0, 5->1`), checks peer identity, loads 8 words from `[16..23]`, and preserves 56 untouched guard words per block.
- **Wrong-axis rank control:** Swapping `x`-major (`rx + 3 * rz`) to `z`-major (`rz + 2 * rx`) in `xpeer_store_3x1x2` is caught with 37 mismatched words across 5 of 6 blocks (including self-targeting on rank 4 where `__isCtaShared` flips from `0` to `1`).

## CUDA 13.5 `sm_121a` Compile Check

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a tests/cluster_dsmem_3x1x2_xpeer/probe.cu -o cluster_dsmem_3x1x2_xpeer_probe
```

## Retained GB10 Capture (`gb10.txt`, Spark A `gpuq` gate job 719)

- **Runs:** 2 consecutive identical runs of `probe.cu` compiled with CUDA 13.5.79 (`nvcc -std=c++17 -O2 -arch=sm_121a`) on Spark A (`NVIDIA GB10`, CC 12.1), nonexclusive `--class gate` job 719.
- **Exact parity:** **864/864 words (3,456 bytes) BIT-EXACT** against unchanged `frozen_ref.txt` (both SHA-256 `c21d3a56ed658542e5b1b0cfc517f357387b506f1032829f0bd5338bf444aebe`) and Release/Debug emulator replays across 4 schedules (8 launches, 3,456 words), with **0 differences**.
- **Controls:** Wrong-axis rank control (`rz + 2 * rx` vs `rx + 3 * rz`) catches 37 mismatched words across 5 blocks; a live 1-bit mutated `gb10.txt` fails (`rc=1`).

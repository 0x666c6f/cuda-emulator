# Portable Depth-Two `1x3x2` Non-Multicast DSMEM Peer-Rank Fixture (`cluster_dsmem_1x3x2_zpeer`)

Standalone fixture (`cluster_dsmem_1x3x2_zpeer`, registered under `CUDA_EMULATOR_FIXTURES` with label `standalone_fixture`) covering the previously uncovered portable depth-two `1x3x2` (`SIZE = 6`, non-power-of-two `y = 3`, `z = 2`) non-multicast DSMEM peer-rank load and store cases.

Job 689 (`2x2x2` multicast) and `#362` (`2x2x1` multicast) are kept untouched.

## What it checks (864 `uint32_t` words = 3,456 bytes across 2 launches)

- **`zpeer_store_1x3x2` (432 words):** Each block maps opposite-`z` peer `ry + 3 * (rz ^ 1)` (`0<->3`, `1<->4`, `2<->5`) via `__cluster_map_shared_rank`, verifies peer identity (`__cluster_query_shared_rank`, `__isClusterShared == 1`, `__isCtaShared == 0`, round-trip back to own pointer), stores 8 unique words to `[8..15]`, and preserves all 56 untouched guard/source words per block (`[0..7]`, `[16..63]`).
- **`zpeer_load_1x3x2` (432 words):** Each block maps diagonal opposite-`z` peer `((ry + 1) % 3) + 3 * (rz ^ 1)` (`0->4`, `1->5`, `2->3`, `3->1`, `4->2`, `5->0`), verifies peer identity, loads 8 words from `[16..23]`, and preserves all 56 untouched guard words per block.
- **Wrong `z`-plane rank control:** Replacing opposite-`z` rank `ry + 3 * (rz ^ 1)` with same-plane rank `ry + 3 * rz` is rejected with 60 word mismatches across all 6 blocks (`query_rank`, `is_cta`, and 8 stored words per block).

## Retained GB10 Capture (`gb10.txt`, Spark A `gpuq` gate job 697)

- **Runs:** 2 consecutive identical runs of `probe.cu` compiled with CUDA 13.5.79 (`nvcc -std=c++17 -O2 -arch=sm_121a`) on Spark A (`NVIDIA GB10`, CC 12.1), nonexclusive `--class gate` job 697.
- **Exact parity:** **864/864 words (3,456 bytes) BIT-EXACT** against the CPU reference and Release/Debug emulator replays across 4 schedules (8 launches, 3,456 words; `gb10.txt` SHA-256 `ccc7be79a5a9a8dfba11dd5cbbdda2a3d711d61f1ab800771a9c59181037e606`), with **0 differences**.
- **Controls:** Wrong `z`-plane rank control (`ry + 3 * rz`) catches 60 mismatched words across all 6 blocks; a live 1-bit mutated `gb10.txt` fails (`rc=1`).

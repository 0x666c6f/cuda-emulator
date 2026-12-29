# Portable `2x2x1` Multicast Boundary Probe (`cluster_multicast_2x2x1_probe`)

Separate CUDA 13.5 `sm_121a` compile probe (`probe.cu`), frozen CPU reference (`frozen_ref.txt`), and multi-schedule emulator replay (`check.cpp`) for the **well-defined hardware cases** of portable `2x2x1` cluster multicast.

The previously submitted `tests/cluster_multicast_bounds/` CPU-only fixture is kept completely untouched.

## Separation: Well-Defined Hardware Cases vs. CPU-Only Rejection Cases

| Category | Scope | Where tested |
|---|---|---|
| **Well-defined hardware cases** | Portable `2x2x1` cluster (`4` blocks, `32` threads/block, `256` B in-range dynamic `smem`): `__cluster_map_shared_multicast` encoding on own & peer first/middle/last valid bytes across valid masks (`1 << rank`, `0x5`, `0xA`, `0xF`), and 32-byte `cp.async.bulk...multicast::cluster` delivery with sparse masks (`0x5`, `0xA`), full mask (`0xF`), per-block markers, and untouched-peer guards | `tests/cluster_multicast_2x2x1_probe/` (`probe.cu` compiled with CUDA 13.5 `sm_121a`, `frozen_ref.txt`, `check.cpp`) |
| **CPU-only rejection cases** | Empty mask `0` target resolution, single-block `mask=2` / `rank=1`, non-portable 12-block `mask=0x1000` / `0x80000000` / `rank=12`, fabricated `uint2` addresses (`rank == SIZE`, `at == 0x3FF`, `at == 0x400 + sm_size`), `sm_size == 0` dynamic targets, and host-side `emu::cluster_multicast_target` | `tests/cluster_multicast_bounds/` (untouched, CPU-only fail-closed contracts) |

## Frozen Reference (`frozen_ref.txt`)

- **4 launches (880 `uint32_t` words = 3,520 bytes):**
  - `encode_2x2x1` (`160` words): `uint2` `(x, y)` for 5 in-range own/peer offsets (`0`, `32`, `255`, peer `0`, peer `255`) × 4 valid masks (`1 << rank`, `0x5`, `0xA`, `0xF`) across all 4 ranks.
  - `sparse_0x5` (`240` words): rank `0` sends 32 B to slot `[8..15]` with `mask = 0x5` (ranks `{0, 2}`); untouched peers `{1, 3}` and all leading/trailing guard words retain their per-block markers `0xC3000000 | (case << 20) | (rank << 16) | word`.
  - `sparse_0xA` (`240` words): rank `2` sends 32 B to slot `[16..23]` with `mask = 0xA` (ranks `{1, 3}`); untouched peers `{0, 2}` and all leading/trailing guard words retain their per-block markers.
  - `full_0xF` (`240` words): rank `3` sends 32 B to slot `[24..31]` with `mask = 0xF` (all 4 ranks); all leading `[4..7]` and trailing `[32..63]` per-block guards remain intact.
- **Wrong-mask control:** Flipping bit 1 of `sparse_0x5` (`0x5 -> 0x7`) corrupts rank 1's 8 untouched-peer guard words (32 bytes) and is detected.

## CUDA 13.5 `sm_121a` Compile Command

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a tests/cluster_multicast_2x2x1_probe/probe.cu -o cluster_multicast_2x2x1_probe
```

## Retained GB10 Capture (`gb10.txt`, Spark A `gpuq` gate job 662)

- **Runs:** 2 consecutive identical runs of `probe.cu` compiled with CUDA 13.5.79 (`nvcc -std=c++17 -O2 -arch=sm_121a`) on Spark A (`NVIDIA GB10`, CC 12.1), nonexclusive `--class gate` job 662.
- **Exact parity:** **880/880 words (3,520 bytes) BIT-EXACT** vs unchanged `frozen_ref.txt` (both files SHA-256 `15be4f5eecbc414eefc75a61eee84eaf3fbce26e6f75a93cb098de68436f175c`), with `launch=0 sync=0` on all 4 cases (`encode_2x2x1`, `sparse_0x5`, `sparse_0xA`, `full_0xF`) and **0 differences**, including all untouched-peer guard words.
- **Replay & controls:** Release and Debug replays match `gb10.txt` across all 16 launches (3,520 words across 4 schedules), the wrong-mask control detects all 8 corrupted untouched-peer guard words (32 bytes), and a live 1-bit mutated `gb10.txt` fails (`rc=1`).

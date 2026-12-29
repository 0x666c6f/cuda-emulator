# `__threadfence_cluster` Conformance Fixture & Bounded CUDA 13.5 Probe

Standalone CPU fixture (`cluster_fence`, built under `-DCUDA_EMULATOR_FIXTURES=ON` with label `standalone_fixture`) and matching bounded CUDA 13.5 probe (`probe.cu`) for `__threadfence_cluster`.

## What this measures separately from ordinary cluster barriers

Ordinary cluster barriers (`__cluster_barrier_arrive()` + `__cluster_barrier_wait()`) combine both **control synchronization** and **cluster-scope memory ordering** in a single collective. This fixture isolates `__threadfence_cluster()` memory visibility from ordinary barrier ordering across 4 portable 1D/2D/3D cluster layouts (`2x1x1`, `4x1x1`, `2x2x1`, `2x2x2`) and 4 emulator schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`), using strictly in-range shared storage (`uint32_t smem[256]`, 1,024 bytes):

1. **`k_fence_handoff` (2-round multi-word DSMEM payload + atomic flag, no intervening barrier):** Each block writes 16 deterministic payload words into its neighbor's in-range DSMEM, calls `__threadfence_cluster()`, and increments the peer's ready flag via `atomicAdd`. The consumer polls its flag, calls `__threadfence_cluster()`, reads all 16 payload words, and signals back for round 1. Zero cluster barriers occur between producer writes and consumer reads across both rounds; initial and final barriers only zero flag slots at launch start and preserve DSMEM lifetime at block exit per CUDA cluster rules.
2. **`k_fence_chain` (transitive multi-hop causal chain, no barriers between hops):** Rank 0 seeds a 4-word state in rank 1's DSMEM, fences with `__threadfence_cluster()`, and signals rank 1 via `atomicAdd`; each rank `1..N-1` polls, fences, transforms the state with its own `(block, rank)`, and forwards it to `(rank + 1) % N` until it returns to rank 0.
3. **`k_fence_relaxed_split` (relaxed barrier + explicit `__threadfence_cluster()`):** Pairs `__cluster_barrier_arrive_relaxed()` (which provides synchronization without ordering prior memory operations) with explicit `__threadfence_cluster()` before arrival and after `__cluster_barrier_wait()`, isolating the fence's memory-ordering role from barrier arrival/wait.

## Verification & GB10 CUDA 13.5 capture

- **GB10 capture (`gb10.txt`):** Captured from `probe.cu` compiled with CUDA 13.5 (`nvcc -O2 -arch=sm_121a`) in one bounded nonexclusive `gpuq` gate job (job 550, `<= 8` blocks/launch, two identical runs, SHA-256 `193efd7d08849d1d12173e0dbe6d7a55779b11d7b357aed34a61f3b3025a109b`). All 12 GB10 launches (3 visibility patterns x 4 portable layouts) returned `launch=0 sync=0` with zero unsupported hardware cases.
- **CPU reference, GB10 parity & fault control:** Every output word across all 48 emulator launches (4 layouts x 4 schedules x 3 patterns, 1,568 words total) matches both the exact CPU reference and `gb10.txt` bit-for-bit, and a 1-bit stale-visibility fault control verifies that any single corrupted word is caught.

# Cluster Peer Read After Asynchronous Copy (`cluster_async_peer`)

Standalone CPU fixture (`cluster_async_peer`, registered under `CUDA_EMULATOR_FIXTURES` with label `standalone_fixture`) verifying a cluster peer reading distributed shared memory after `__pipeline_memcpy_async` + `__pipeline_commit` + `__pipeline_wait_prior(0)`.

## Defined reference & schedule coverage

- **Layouts & schedules:** 4 portable 1D/2D/3D cluster layouts (`2x1x1`, `4x1x1`, `2x2x1`, `2x2x2`) x 4 emulator schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`) = **16 launches (5,376 bytes verified)**.
- **Transfers verified per block (in-range `[0, 48)` of 1,024-byte logical dynamic `smem`):** 4-byte, 8-byte, 16-byte, and 16-byte with `zfill=4` (12 source bytes + 4 zero-filled bytes), plus untouched sentinel bytes `[4..7]` (`0x3C`).
- **Defined synchronization:** Each producer block issues `__pipeline_memcpy_async`, calls `__pipeline_commit()` and `__pipeline_wait_prior(0)`, synchronizes intra-block with `__syncthreads()`, and synchronizes inter-block with `__cluster_barrier_arrive()` + `__cluster_barrier_wait()` before neighbor `(RANK + 1) % SIZE` reads the copied bytes through `__cluster_map_shared_rank`.

## Test-local fault controls for missing synchronization

1. **Missing copy completion (`omit_wait`):** Producer omits `__pipeline_wait_prior(0)` before the cluster barrier; the emulator poisons in-flight `cp.async` destinations with `0xA5` until wait completes, so all 44 copied bytes per block (176/176 bytes across 4 blocks) mismatch the reference and are caught.
2. **Missing cluster barrier (`omit_cluster_barrier`):** Producer omits the cluster barrier before peer reads under descending block order, causing peer blocks to observe stale sentinel bytes (`0x3C`) instead of the copied payload.

## The same kernel under the race check

`cluster_async_peer_races` is this source linked with `cuda_emulator::races`. It runs all 4 layouts x 4 schedules in each of 4 modes, 64 launches, each in a child process:

| Mode | Result |
|---|---|
| Defined reference | Completes with the reference bytes and no report |
| No wait before the cluster barrier | Stops: the read `was of the destination of a cp.async in flight` |
| No cluster barrier | Stops: `a data race in shared memory` |
| No wait at all | Stops: `a thread ends with a cp.async it never waited for`, a rule that also holds without the race check |

A read by a peer is recorded with the shared memory of the block that owns the bytes. The store of that block's wait finds it there, so the launch stops at the producer's wait and not at the read.

What it does not cover:

- The message gives the reading thread's number within its block, and the block named at its end is the producer. It does not name the block that read.
- What the peer does between its read and the producer's wait has already run.

These are checks on the CPU. The faulty modes are undefined on a device, so there is no GB10 capture of them; the capture of the defined order between blocks is `tests/cluster/gb10.json`.

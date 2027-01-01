# Fenced relaxed cluster barrier in 12-block clusters

The documented order for `__cluster_barrier_arrive_relaxed`, in 2 clusters of 12 blocks of 64 threads, the non-portable size a GB10 runs once the kernel allows it:

1. Each thread stores into the shared memory of rank (r + 5) mod 12 through `__cluster_map_shared_rank`.
2. It calls `__threadfence_cluster()`.
3. It calls `__cluster_barrier_arrive_relaxed()` and `__cluster_barrier_wait()`.
4. Only then does it read what arrived in its own block.

Each block records its 64 received words and 2 guards: 1,536 words received and 48 guards.

**Control (`--no-fence`, emulator only):** it leaves the fence out. A relaxed arrival does not order the stores before it, so the emulator's race check, linked as `cuda_emulator::races`, has to stop the launch with "a data race in shared memory".

**Emulator mutant:** an emulator whose `__threadfence_cluster` does nothing is stopped the same way, even with the fence in place.

**One source for both sides:** `check.cpp` builds for both. nvcc builds it unchanged for sm_121a, where it emits `fence.sc.cluster`, then `barrier.cluster.arrive.relaxed` and `barrier.cluster.wait`. GB10 gate 2310 gave the 24 block records in `gb10-2310.txt`. `installed.py` replays them from a relocated consumer linked with the race check, and checks the control there too.

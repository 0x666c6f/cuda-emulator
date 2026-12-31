# Installed cluster group replay

Cluster groups build on the cooperative group support from #205 and the
cluster primitives from #213. The package installs the public
`<cooperative_groups.h>` header and uses the existing simulator archive.
The standalone consumer uses the exported `cuda_emulator::cuda_emulator`
target. It exercises implicit
conversion to `thread_group`, including generic synchronization.

Define `CUDA_EMU_ENABLE_CLUSTER` before including the emulator headers.
The wrapper uses the simulator's existing cluster coordinates, mapping,
arrival and wait functions. A copied `thread_group` keeps the cluster
operations through a table of static functions. No mask bit is reserved
and the erased representation is the same with the switch on and off.
Compared with the #205 draft, the extra pointer changes the size of the
generic type. Rebuild consumers together.

## Hardware evidence

The checked input is the original GB10 capture `cg-cluster-gb10.bin`.
Its 1,376,256 bytes have SHA-256
`d7326fa187a5ffd118fd18c422841a8c8aead6320ea5d84f1c88c02e9a57f876`.
The kernel used for the CPU comparison is identical to the captured kernel.
Only the launch and allocation paths differ. Each worker supplies its own
dynamic shared region. The CPU runner enables nonportable sizes above eight.

- Each launch has two clusters of 64-thread blocks. The 15 shapes cover
  widths 1 through 12 and shapes 3×2×1, 1×2×2 and 2×2×2.
- Every thread emits 28 words. Fields 0–21 describe the coordinates,
  ranks, sizes and generic type. Fields 22–27 check local and peer
  addresses, cross-warp reads, a remote store and remapping back to the
  original block. The test uses both variants of the split barrier.
- Six CPU schedules vary block order, warp order, seed and simultaneous
  workers. The checker verifies each field independently, checks the
  capture digest and compares all bytes. A separate generated kernel
  flips one bit in the peer store from thread 63 of block 1 before the
  barrier. Exactly field 25 for thread 0 of block 0 in the two-block
  case must change. The same checker must reject it.
- Six invalid uses must stop with the expected message. They cover
  partitioning typed and erased clusters, a negative rank, a local
  address, a duplicate arrival and waiting without an arrival.

The scope is limited to the captured shapes and one-dimensional blocks
of whole warps. The replay is registered by default when `BUILD_TESTING` is enabled.

## Reproduce

Set `build` to an existing build directory, `mode` to Debug or Release,
`CACHE` to the shared compiler launcher and `SCCACHE_DIR` to the shared
cache. Use an empty installation prefix and a fresh consumer configuration.
CMake 3.19+ and GNU C++17 are required. The CPU replay needs no GPU.

```bash
set -e
ulimit -c 0
export SCCACHE_CACHE_SIZE=20G
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_C_COMPILER_LAUNCHER="$CACHE" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE" \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build" --target cuda_emulator_sim cuda_emulator_races -j2
cmake --install "$build" --prefix "$prefix"
python3 -IB tools/check_core.py --package "$prefix"
cmake -S tests/cooperative_groups/cluster -B "$build/consumer" \
  -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build/consumer" -j2
ctest --test-dir "$build/consumer" -V --no-tests=error
```

The two block tests, cg_blocks_off and cg_blocks_on, repeat the #205
hardware replay over 15 schedules with cluster support off and on. Both run
in the root build and in the installed consumer, where they link the same
installed archive as the cluster replay.

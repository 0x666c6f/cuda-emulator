# Installed cooperative group invocation replay

The consumer includes public `<cooperative_groups.h>` from the installed
prefix and links `cuda_emulator::cuda_emulator`. Its alternate-election
control uses a generated copy of just the installed invoke detail header.
The overlay covers static single-warp tiles and coalesced groups.

## Run

Use GNU C++17, Python 3 and CMake 3.19+. Set `build` to an existing emulator
build directory for the chosen configuration, `mode` to Debug or Release,
`CACHE` to the shared compiler launcher and `SCCACHE_DIR` to its cache
directory. Use an empty installation prefix and fresh consumer build.

```bash
set -e
ulimit -c 0
export SCCACHE_CACHE_SIZE=20G
testdir="$PWD/tests/cooperative_groups/invoke"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_C_COMPILER_LAUNCHER="$CACHE" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE" \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build" --target cuda_emulator_sim cuda_emulator_races -j2
cmake --install "$build" --prefix "$prefix"
python3 -IB tools/check_core.py --package "$prefix"
cmake -S "$testdir" -B "$build/consumer" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build/consumer" -j2
ctest --test-dir "$build/consumer" -V --no-tests=error
```

## Checks

Each sweep has 108 blocks of 64 threads. The first 12 blocks exercise widths
1, 2, 4, 8, 16 and 32 with both typed and erased parents. The other 96 blocks
receive 192 distinct masks covering cardinalities 1 through 32, every singleton,
missing lanes, alternating bits, gaps, high lanes and reproducible irregular sets.

The checker builds the groups from the launch inputs. It checks every inactive slot
and sums per-thread callback counts independently for a void functor, a float
lambda and a 32-byte packet functor. It verifies source tags and compares every
received word with the actual sender's record, including the float NaN payload.
Each positive sweep checks 444 groups, 3,809 participants and 34,281 broadcast words.

The control executable varies the elected members separately for each operation
using a generated, private header. This tests that any participating sender works.
It makes no prediction about hardware election. Three negative sweeps repeat each
API in turn and flip a single payload bit at one recipient in the first sparse
group. Each must produce its own diagnostic at the intended location.
The same tests run with block and warp order both set to ascending, descending
and seeded:17.

## GB10 capture and replay

Spark A ran the 108-block sweep once in non-exclusive gpuq dev job 278.
CUDA 13.5.79 compiled the same kernel with NVIDIA headers for sm_121a.
The capture used NVIDIA GB10 (sm_121). Each of the 444 groups invoked
each of three callbacks exactly once, for 1,332 invocations.

The 768-byte input contains 192 little-endian mask words. The 663,552-byte
capture contains one 24-word record for each thread, in block and then
thread order. The record layout is defined in `invoke.cpp`. Inactive records
are zero. The test checks the mask generator and capture digest before replay.

Both installed CPU builds matched the full 663,552-byte job 278 trace,
including all 34,281 delivered words, bit for bit in all three orders. The checker infers each winner separately on each side. It validates
every received word against the actual sender and checks that sender's payload
against the input-derived tag. If the sender agrees with GB10, it also compares
the corresponding record fields directly. The alternate control changed
the winners in 284, 284 and 217 groups respectively. Of its delivered words,
31,769 came from different valid senders. A separate control flips the high
bit of the final packet word for one recipient in a copy of the GPU trace.

The CPU replay needs no GPU. For a fresh hardware capture on Spark A, use
a new output name and the shared compiler launcher. The commands below
use the same test directory and build variables as above.

```bash
"$CACHE" nvcc -std=c++17 -O3 -arch=sm_121a -x cu -c "$testdir/invoke.cpp" -o build/cg_invoke_device.o
nvcc -arch=sm_121a build/cg_invoke_device.o -o build/cg_invoke_capture
gpuq run --class dev --owner "Emu Cooperative Groups" --name cg-invoke-444 --max-minutes 2 -- \
  bash -ec 'set -C; "$1" 0 < "$2/invoke-masks.bin" > "$3"' capture \
  "$PWD/build/cg_invoke_capture" "$testdir" "$PWD/build/invoke-fresh.bin"
```

The in-tree replay is registered when `BUILD_TESTING` is enabled. The hardware trace identifies one legal
set of elections. Future captures can choose different participants.

# Installed async-copy replay

The standalone consumer links the installed emulator through its exported
`cuda_emulator::cuda_emulator` target. The in-tree build registers the same
replay when `BUILD_TESTING` is enabled. The test-local adapter supplies
the 16-byte-aligned global-to-shared case using the installed copy and
wait primitives. The adapter stays with this fixture.

## Run

Install the candidate into an empty prefix. Set `emulator` to this checkout, `build` to an existing emulator build
directory for Debug or Release, `mode` to the corresponding build type,
`CACHE` to the shared compiler launcher and `SCCACHE_DIR` to the shared
cache directory. Run from this fixture directory.

```bash
set -e
ulimit -c 0
export SCCACHE_CACHE_SIZE=20G
cmake -S "$emulator" -B "$build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_C_COMPILER_LAUNCHER="$CACHE" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE" \
  -DCMAKE_CUDA_COMPILER_LAUNCHER="$CACHE"
cmake --build "$build" --target cuda_emulator_sim cuda_emulator_races -j2
cmake --install "$build" --prefix "$prefix"
python3 -IB "$emulator/tools/check_core.py" --package "$prefix"
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER_LAUNCHER="$CACHE"
cmake --build "$consumer_build" -j2
ctest --test-dir "$consumer_build" -V --no-tests=error
```

Set `consumer_build` to a fresh directory, separate from the emulator
build. This consumer needs CMake 3.16+, GNU C++17 and Python 3.10+.

## Capture and controls

The retained capture is the 51,200-byte output from Spark A GB10 job 308.
It contains 320 thread records followed by four shared-memory snapshots
per block. The test checks 25,280 guard bytes and 7,120 completed payload
bytes against an independent byte oracle and compares the entire output
under ascending, descending and seeded:17 schedules. The snapshots are
taken after `wait_prior<2>`, `wait_prior<1>`, `wait` and the reused batch's
`wait_prior<0>`.

The fixture zeros unavailable payload slots in each snapshot. Hardware
can finish copies in advance of the required wait. The two early-completion
controls validate the deterministic CPU adapter by forcing completion at
submission and at the first partial wait. The third control flips one
guard bit in a copy of the retained capture. All must be rejected.

Capture SHA-256 `0e04f5ee080a90ebd60b1fa602bb2c4afc9154541154b6cb81a29e84bf32710f`.

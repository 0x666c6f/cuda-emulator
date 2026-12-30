# Static tile scan-update exactness fixture

Four 32-thread blocks each exercise their first static 8-lane tile.
Lanes contribute 1 through 8 in rank order to both scan operations.
Each operation has its own device-scope unsigned atomic reference
seeded at 7. The first tile synchronizes before reporting the final
atomic values. Only that tile accesses its destinations.

The inclusive results are 8, 10, 13, 17, 22, 28, 35, 43.
The exclusive results are 7, 8, 10, 13, 17, 22, 28, 35.
Both atomics finish at 43. The frozen oracle was checked against the
independently calculated lane values from the compile inventory.

The binary output contains four 80-byte records in block order. Each
has eight inclusive results, eight exclusive results, then the leading
guard, final inclusive atomic, final exclusive atomic and trailing
guard. All words are little-endian 32-bit unsigned integers.
SHA-256 of `expected.bin` is
`013368d177a874de8ff1652e826012965d193424bc747d96bf203b677b394fb7`.

The CPU path uses the existing emulator scans with a fixture-local
reference for updating the destinations. Debug and Release replayed
the full 320 bytes in ascending, descending and seeded:17 orders.
Each rejected the wrong-lane control, which replaces exclusive lane
3 in block 0 with 12 instead of 13 and leaves all other words intact.
Run `python3 -IB check.py /path/to/cpu-executable` to repeat the checks.

## Installed replay

Configure this directory as a standalone CMake project. Set `CMAKE_PREFIX_PATH`
to a clean installed emulator prefix for the matching build mode.

```sh
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$consumer_build"
ctest --test-dir "$consumer_build" -V --no-tests=error
```

The CUDA path uses the public `inclusive_scan_update` and
`exclusive_scan_update` APIs. CUDA 13.5.79 compiled and linked the
probe for `sm_121a` with
`nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
The capture executable prints exactly 320 bytes on success.

## GB10 results

Spark A job 611 completed in one nonexclusive gate job capped at two
minutes. All 320 bytes matched the frozen oracle, including all 64
lane results, eight final atomic values of 43, and eight guards.
Debug and Release replayed the same bytes across all three orders.
Each run rejected the wrong exclusive lane value. The separate
`gb10.bin` has the same SHA-256 as the unchanged frozen oracle.

Use `python3 -IB check.py /path/to/cpu-executable gb10.bin` to validate
the retained capture alongside the CPU replay.

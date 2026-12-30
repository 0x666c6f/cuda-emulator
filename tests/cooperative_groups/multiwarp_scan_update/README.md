# Static 64-lane scan update

A single static 64-lane tile exercises inclusive and exclusive scan
update with device-scope unsigned atomic references. Each operation has
a separate destination seeded at 7. The input values are deliberately
nonuniform and use different patterns in the two warps. The first
32 inputs sum to 189. Both final atomics must reach 444.

| Lane | Input | Inclusive | Exclusive |
|---|---:|---:|---:|
| 31 | 6 | 196 | 190 |
| 32 | 5 | 201 | 196 |
| 33 | 10 | 211 | 201 |

The frozen 528 bytes contain 64 inclusive results, 64 exclusive results,
a leading guard, both final atomics and a trailing guard. The words are
little-endian unsigned 32-bit values. The oracle calculates a single
prefix across the complete input independently of the CPU fixture's
warp-local calculation. SHA-256 of `expected.bin` is
`60f423f921c5c9b50b92bd7547dc8a2765195310136249d89fe7ca9fcd0306a3`.

The isolated CPU contract builds with `c++ -std=c++17 fixture.cpp -o cpu`.
Run `python3 -IB check.py ./cpu`. Debug and Release both matched the
complete oracle and rejected the restart control. The control drops
the first warp's contribution from both second-warp prefix results
while preserving both final atomics. At lane 32 that produces 12
inclusive and 7 exclusive, compared with 201 and 196.

## Installed replay

Configure this directory as a standalone CMake project. Set `CMAKE_PREFIX_PATH`
to a clean installed emulator prefix for the matching build mode.

```sh
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$consumer_build"
ctest --test-dir "$consumer_build" -V --no-tests=error
```

The consumer uses the installed CMake target. Its CPU branch models the
scan contract locally; the capture comes from the public CUDA calls.

CUDA 13.5.79 compiled and linked the public APIs for `sm_121a` with
`nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
The capture prints 528 raw bytes on success. The CPU contract does not
invoke an emulator multi-warp collective.

## GB10 results

Spark A job 661 completed in one nonexclusive gate job capped at two
minutes. Both 64-lane sequences, both final atomics and the guards
matched the unchanged frozen reference. Lane 32 returned 201 inclusive
and 196 exclusive. Both atomics reached 444. The separate `gb10.bin`
has the same SHA-256 as `expected.bin`.

Use `python3 -IB check.py /path/to/cpu-executable gb10.bin` to validate
the retained capture and CPU replay together. Debug and Release both
matched all 528 bytes and rejected the restarted prefix at lane 32.

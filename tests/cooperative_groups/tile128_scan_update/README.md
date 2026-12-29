# Two disjoint static 128-lane scan updates

One 256-thread CUDA block runs two independent static 128-lane tiles.
Each operation in each tile has a separate device-scope unsigned
atomic reference. Tile 0 starts its inclusive and exclusive destinations
at 7 and 13, respectively. Tile 1 starts at 101 and 211. Each tile uses
nonuniform inputs across all four warps.

| Tile | Lane 32 inclusive / exclusive | Lane 64 inclusive / exclusive | Lane 96 inclusive / exclusive | Final inclusive / exclusive atomics |
|---|---:|---:|---:|---:|
| 0 | 208 / 204 | 399 / 397 | 592 / 592 | 783 / 789 |
| 1 | 390 / 499 | 685 / 784 | 977 / 1083 | 1252 / 1362 |

The frozen 2,080 bytes contain two 1,040-byte records, one per tile.
Each contains 128 inclusive results, 128 exclusive results, a leading
guard, both final atomics and a trailing guard. The words are 32-bit
little-endian. SHA-256 of `expected.bin` is
`a2911811d1ac6b280bd2a15e9780b83bffe5c022aa5b146eee00d5904bca9536`.

The isolated CPU contract scans each warp and propagates the preceding
warp totals. The Python oracle independently scans each complete tile.
The wrong-destination control routes tile 1's exclusive operation to
tile 0's destination in the CPU contract, after tile 0's own update.
It changes the two exclusive atomics from 789 and 1,362 to 1,940 and
211. The checker verifies the exact faulty output, then rejects it
against the frozen oracle. Debug and Release both passed these checks.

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

Build the CPU contract with `c++ -std=c++17 fixture.cpp -o cpu` and run
`python3 -IB check.py ./cpu`. CUDA 13.5.79 compiled and linked the public
probe with `nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
The CUDA executable prints 2,080 raw bytes on success.

## GB10 results

Spark A job 688 completed in one nonexclusive gate job capped at two
minutes. Both tiles' complete inclusive and exclusive outputs, all four
final atomics and all four guard words matched the frozen oracle. The
separate `gb10.bin` has the same SHA-256 as the unchanged reference.

Use `python3 -IB check.py /path/to/cpu-executable gb10.bin` to validate
the retained capture and CPU replay together. Debug and Release both
matched all 2,080 bytes and rejected the wrong-destination control.

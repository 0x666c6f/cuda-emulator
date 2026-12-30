# Sparse coalesced-group scan updates

Four 32-thread blocks exercise different sparse masks. Active lanes
use compact rank plus one as their input. The CPU reference expects
one group per mask and computes prefix results in compact rank order.

| Mask | Active count | Final value for each atomic |
|---|---:|---:|
| `0x80080824` | 5 | 22 |
| `0xaaaaaaaa` | 16 | 143 |
| `0x20000000` | 1 | 8 |
| `0x41010010` | 4 | 17 |

Each group uses separate device-scope unsigned atomic references for
inclusive and exclusive scan, both seeded at 7. The physical leader
identifies the group's destinations, so a valid alternate CUDA grouping
can be diagnosed without mixing different groups' updates. The output
also records actual group size, compact rank and physical leader.
CUDA grouping is opportunistic. A future capture should report any
alternate grouping explicitly and retain the original CPU expectation.

The binary is 128 physical-lane records, each seven little-endian 32-bit
words: group size, compact rank, physical leader, inclusive result,
exclusive result, final inclusive atomic and final exclusive atomic.
All 102 inactive rows retain the guard pattern in the first five words
and seed 7 in both atomic words. Active nonleaders also retain their
atomic seeds. The frozen CPU output contains 3,584 bytes. SHA-256:
`6a5bd1eef18fcbc3aaaf62f54127b84c14d1ba91d957d56816c0966f902b7b21`.

The CPU path uses the existing emulator scans with a fixture-local
reference for updating the destinations. The control substitutes the
physical lane number for the reported rank and uses it to form the
wrong input. Collective membership and rank stay valid. Run
`python3 -IB check.py /path/to/cpu-executable` to verify the oracle
and independently predict and reject the full faulty output.

## Installed replay

Configure this directory as a standalone CMake project. Set `CMAKE_PREFIX_PATH`
to a clean installed emulator prefix for the matching build mode.

```sh
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$consumer_build"
ctest --test-dir "$consumer_build" -V --no-tests=error
```

CUDA 13.5.79 compiled and linked the public scan-update probe for
`sm_121a` with `nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
The capture prints 3,584 bytes of raw records on success.

## GB10 results

Spark A job 631 completed in one nonexclusive gate job capped at two
minutes. All four masks formed the expected groups. All 3,584 bytes
matched the unchanged frozen oracle, including both scan results,
both final atomics per group and all 102 inactive guarded rows.
The separate `gb10.bin` has the same SHA-256 as `expected.bin`.

Use `python3 -IB check.py /path/to/cpu-executable gb10.bin` to validate
the retained capture and replay together. Debug and Release matched the
capture in ascending, descending and seeded:17 orders. All six replays
caught physical lane 2 being used in place of compact rank 0.

# Unsigned 32-bit scan wraparound

Four 32-thread blocks each exercise their first static 8-lane tile.
They call the public inclusive and exclusive scan APIs with unsigned
32-bit inputs and `cg::plus`. Cases cover wrap to zero, repeated
wrap, a carry from two high-bit operands and wrap on the last lane.

The frozen oracle computes each prefix with Python integers and masks
it to 32 bits. The output has 32 rows in case and lane order, with
inclusive and exclusive values zero-extended into two little-endian
64-bit words per row. The wider record lets the checker see a
retained carry above bit 31. The negative control uses an unmasked
64-bit running sum. Its low 32 bits are correct, but it first writes
`0x100000000` instead of zero at case 0, inclusive lane 2.

Spark A GB10 job 696 ran once as a nonexclusive gate capped at two
minutes. All 512 bytes matched the frozen oracle, including both
prefixes at every lane. Debug and Release replayed the capture in
ascending, descending and seeded:17 order and rejected the widened
carry in each run. Both `expected.bin` and `gb10.bin` have SHA-256
`1057616a3b0e45e9e07c8ab23edf028c8e18b6236c32d4e0110b33fe502382ee`.

## Installed replay

Configure this directory as a standalone CMake project. Set `CMAKE_PREFIX_PATH`
to a clean installed emulator prefix for the matching build mode.

```sh
cmake -S . -B "$consumer_build" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$consumer_build"
ctest --test-dir "$consumer_build" -V --no-tests=error
```

For CUDA 13.5 use
`nvcc -std=c++17 -O3 -arch=sm_121a -x cu fixture.cpp -o capture`.
The capture emits the raw 512-byte record.

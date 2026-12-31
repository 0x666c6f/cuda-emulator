# Unsigned 64-bit exclusive XOR in four-lane tiles

The first three tiles cancel repeated bits in both words, the upper word
only, and the lower word only, respectively. A fourth tile uses disjoint
bits. Each last operand sets bits absent from all earlier operands. Its
bits must stay out of every exclusive prefix. Rank zero returns zero.

The OR control retains repeated bits and changes exactly six prefixes.
Both 2,048-byte records check 112 inactive values and 256 guards. The
relocated CTest runs ascending, descending and seeded schedules against
both 2,048-byte GB10 captures from job 1324. The checker compares the
captures with independent prefix and guard expectations. Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_exclusive_xor`.

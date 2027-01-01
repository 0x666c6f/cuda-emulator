# Unsigned 64-bit inclusive OR in four-lane tiles

Each tile accumulates bits in both 32-bit words. The first tile repeats an
upper-word bit at rank one, the second repeats a lower-word bit at rank
two, and the third repeats bits in both words at rank three. The fourth
uses disjoint bits throughout. The final operand adds new bits in both
words in every tile, so every final inclusive prefix must include them.

The XOR control cancels repeated bits and changes exactly six prefixes.
Both 2,048-byte records check 112 inactive values and 256 guards. The
relocated CTest runs ascending, descending and seeded schedules against
both 2,048-byte GB10 captures from job 1339. The checker compares the
captures with independent prefix and guard expectations. Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_inclusive_or`.

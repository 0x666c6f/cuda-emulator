# Equal-value control for unsigned 64-bit tile inclusive minimum

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`less<unsigned long long>`. Every operand in each tile shares an upper
word. In the first three cases the last operand lowers the minimum,
including a case where bit 31 of the lower word clears. A fourth case
keeps the previous minimum.

The control substitutes the preceding minimum itself as the last operand.
The first three prefixes stay identical. Only the final prefix changes in
the first three cases, and the fourth case remains unchanged. Each record
checks 112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
both 2,048-byte GB10 captures from job 1288. The checker also compares
the captures with independent prefix and guard expectations. Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_inclusive_min_tie`.

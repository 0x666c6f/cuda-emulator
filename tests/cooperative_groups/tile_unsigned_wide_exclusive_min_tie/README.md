# Equal-value control for unsigned 64-bit tile exclusive minimum

Four-lane tiles call `cooperative_groups::exclusive_scan` with
`less<unsigned long long>`. Every operand in each tile shares an upper
word. In the first three cases the penultimate operand lowers the minimum.
The control replaces that operand with the minimum of the first two lanes
and changes only the final prefix in those cases. A fourth case keeps the
minimum with either input. All four rank-zero outputs are zero. The last
operand in each tile is lower than every earlier operand and is excluded
from every output. Each record checks 112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
both 2,048-byte GB10 captures from job 1301. The checker compares the
captures with independent prefix and guard expectations. Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_exclusive_min_tie`.

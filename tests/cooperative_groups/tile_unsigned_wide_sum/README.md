# Unsigned 64-bit tile sum with carry

The four-lane fixture reduces independent upper and lower words with
`cooperative_groups::plus<unsigned long long>`. Earlier captures cover
generic 64-bit sums. These operands isolate one carry into the upper word,
two carries, wrap from UINT64_MAX to zero, and a no-carry baseline.

The fault control adds the two 32-bit words separately, dropping the carry.
It changes twelve active results. Each 2,048-byte record also checks all
112 inactive values and both guards for each of the 128 lanes.

The installed CTest runs ascending, descending and seeded schedules against
the two byte-exact captures from Spark A GB10 job 1150 and independent
CPU expectations. The same fixture builds for GB10 with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_sum`.

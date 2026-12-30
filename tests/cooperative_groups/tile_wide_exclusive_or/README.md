# Unsigned 64-bit tile exclusive OR scan

Four-lane tiles call `cooperative_groups::exclusive_scan` with
`bit_or<unsigned long long>`. Rank zero returns zero. Bit 63 enters the
later prefixes at different ranks across the first three cases. In the
fourth case the only wide operand is last, so none of the exclusive
prefixes include it.

The low-word-only control computes 32-bit prefixes and zero-extends them.
It changes six upper words. Both records also check four rank-zero values,
112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1189 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_exclusive_or`.

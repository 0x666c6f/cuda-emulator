# Unsigned 64-bit tile inclusive AND scan

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`bit_and<unsigned long long>`. Upper bits disappear at different prefixes.
The last three cases clear the entire upper word at ranks 2, 1 and 3
respectively. All final prefixes depend on the last lane.

The low-word-only control computes 32-bit prefixes and zero-extends them.
It changes ten upper words. Both records also check 112 inactive values
and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1200 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_inclusive_and`.

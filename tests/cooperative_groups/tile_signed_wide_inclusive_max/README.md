# Signed 64-bit tile inclusive maximum scan

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`greater<long long>`. The signed maximum crosses from negative to
nonnegative at ranks 1, 2 and 3. The last case stays negative and checks
ordering when two operands share the same upper word.

The fault control compares the original 64-bit words as unsigned. It
changes six active prefixes. Both records also check 112 inactive values
and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1211 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_signed_wide_inclusive_max`.

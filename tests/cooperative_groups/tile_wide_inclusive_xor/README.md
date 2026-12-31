# Unsigned 64-bit tile inclusive XOR scan

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`bit_xor<unsigned long long>`. Each pair of cases shares its complete
low-word input sequence, so differing prefixes are attributable to the
upper words. The cases include cancellation in either half and exact zero.

The low-word-only control computes the same prefixes at 32 bits and
zero-extends them. It changes eight upper words. Both records also check
112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1181 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_inclusive_xor`.

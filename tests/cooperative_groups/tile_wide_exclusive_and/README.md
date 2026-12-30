# Unsigned 64-bit tile exclusive AND scan

The four-lane fixture uses `cooperative_groups::exclusive_scan` with
`bit_and<unsigned long long>`. CUDA 13.5 value-initializes rank zero for
this operator, giving zero. Each later rank receives the bitwise AND of
only the preceding operands. The masks check independent upper and lower
words, including upper-only, lower-only, and zero prefixes.

The control substitutes the all-ones AND identity at rank zero and changes
exactly four results. Both records also check 112 inactive values and 256
guards. The relocated CTest runs ascending, descending and seeded schedules.

The replay checks byte-exact Spark A GB10 job 1164 captures and independent
CPU expectations.
Compile the probe with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_exclusive_and`.

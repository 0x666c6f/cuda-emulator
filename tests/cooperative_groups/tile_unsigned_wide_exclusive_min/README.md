# Unsigned 64-bit tile exclusive minimum

Four-lane tiles call `cooperative_groups::exclusive_scan` with
`less<unsigned long long>`. Rank zero returns zero. Each later rank considers
only earlier operands. The cases distinguish high-bit ordering, equal upper
words with different lower words, and a final operand excluded from its own
prefix.

The control interprets the same operand bits as signed and changes five
active prefixes. Both records also check four rank-zero values, 112 inactive
values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1239 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_exclusive_min`.

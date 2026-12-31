# Unsigned 64-bit tile inclusive minimum

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`less<unsigned long long>`. The first pair shares three operands, then
differs in the low word of the fourth operand. Its final prefixes differ
solely in the low word, even though its exclusive prefixes would agree.
The other cases put high-bit transitions in the last lane.

The control interprets the same operand bits as signed and changes eight
active prefixes. Both records also check 112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1258 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_inclusive_min`.

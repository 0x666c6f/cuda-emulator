# Unsigned 64-bit tile inclusive maximum

Four-lane tiles call `cooperative_groups::inclusive_scan` with
`greater<unsigned long long>`. The first pair shares three operands, then
differs in the low word of the fourth operand. Only the first tile gains a
new maximum at the fourth lane, without changing its upper word. The other
cases distinguish signed and unsigned ordering across bit 63.

The control interprets the same operand bits as signed and changes nine
active prefixes. Both records also check 112 inactive values and 256 guards.

The relocated CTest runs ascending, descending and seeded schedules against
the byte-exact Spark A GB10 job 1277 captures and independent CPU expectations.
Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_inclusive_max`.

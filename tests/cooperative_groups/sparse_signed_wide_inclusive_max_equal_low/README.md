# Signed 64-bit inclusive maximum with equal low words

Four sparse coalesced lanes use operands whose low words all equal 0x6d.
The first negative value remains the signed maximum through rank two.
Lane 31 is the sole new maximum after rank zero. Its own positive value
is included at compact rank three after eleven inactive lanes.

All three 768-byte GB10 records cover 28 inactive rows and 64 guards
across three schedules. Unsigned order changes only lane 31. Exclusive
selection changes lanes 1 and 31. Spark A gate 1783 supplied all three captures.

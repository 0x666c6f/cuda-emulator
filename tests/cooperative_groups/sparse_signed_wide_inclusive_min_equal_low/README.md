# Signed 64-bit inclusive minimum with equal low words

Four sparse coalesced lanes use operands whose low words all equal 0x77.
The first value remains the signed minimum through rank two. Lane 31 is
the sole new minimum after rank zero. Its own negative value is included
at compact rank three after nine inactive lanes.

All three 768-byte GB10 records cover 28 inactive rows and 64 guards
across three schedules. Unsigned order changes only lane 31. Exclusive
selection changes lanes 2 and 31. Spark A gate 1770 supplied all three captures.

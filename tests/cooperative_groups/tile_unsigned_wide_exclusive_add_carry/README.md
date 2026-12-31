# Adjacent unsigned 64-bit exclusive sum tiles

Two adjacent four-lane tiles in one warp each carry from the low word
into the high word and start at zero. The first tile's total ends in
0xfffffffc, so adding the second tile's first operand would carry again
if the two tiles were combined.

All three 768-byte GB10 records cover 24 inactive rows and 64 guards
across three schedules. Adding high and low words independently
changes four prefixes. Using one eight-lane tile changes all four
second-tile prefixes. Spark A gate 1993 supplied all three captures.

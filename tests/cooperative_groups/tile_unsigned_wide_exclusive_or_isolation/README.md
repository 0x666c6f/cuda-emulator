# Adjacent unsigned 64-bit exclusive OR tiles

Two adjacent four-lane tiles in one warp accumulate disjoint sets of upper
and lower bits. Both start at zero and exclude their own final operand.
Using one eight-lane tile imports the first tile's bits into every
second-tile prefix, including the second tile's rank zero.

Both 768-byte GB10 records cover 24 inactive rows and 64 guards across three
schedules. Spark A gate 1924 supplied both captures.

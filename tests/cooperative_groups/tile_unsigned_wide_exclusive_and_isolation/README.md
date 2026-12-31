# Adjacent unsigned 64-bit exclusive AND tiles

Two adjacent four-lane tiles in one warp clear different upper and lower
bits. Each starts at zero and retains only its own prior operands. The
first tile's final AND has no common bits with the second tile's operands.
Using one eight-lane tile therefore changes all four second-tile prefixes:
its first prefix inherits the first tile's AND, and the next three are zero.

Both 768-byte GB10 records cover 24 inactive rows and 64 guards across three
schedules. Spark A gate 1895 supplied both captures.

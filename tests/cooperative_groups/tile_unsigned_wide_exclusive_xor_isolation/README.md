# Adjacent unsigned 64-bit exclusive XOR tiles

Two adjacent four-lane tiles in one warp cancel repeated high and low bits
within their own tile. Both start at zero. The second tile also returns
zero at rank two after its first two equal operands. Using one eight-lane
tile changes all four second-tile prefixes, including both zeros.

Both 768-byte GB10 records cover 24 inactive rows and 64 guards across three
schedules. Spark A gate 1962 supplied both captures.

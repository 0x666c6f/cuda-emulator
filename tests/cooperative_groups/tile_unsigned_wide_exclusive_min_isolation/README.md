# Adjacent unsigned 64-bit exclusive minimum tiles

Two adjacent four-lane tiles in one warp use opposite operand order.
The first tile decreases and ends with an excluded minimum. The second
starts at zero and keeps only its own first operand. A single eight-lane
tile changes all four second-tile prefixes, including the rank-zero result.

Both 768-byte GB10 records cover 24 inactive rows and 64 guards across three
schedules. Spark A gate 1860 supplied both captures.

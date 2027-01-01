# Adjacent unsigned 64-bit exclusive maximum tiles

Two adjacent four-lane tiles in one warp use opposite operand order.
The first tile increases and ends with an excluded maximum. The second
starts at zero and keeps only its own first operand. A single eight-lane
tile changes all four second-tile prefixes, including the rank-zero result.

Both 768-byte GB10 records cover 24 inactive rows and 64 guards across three
schedules. Spark A gate 1829 supplied both captures.

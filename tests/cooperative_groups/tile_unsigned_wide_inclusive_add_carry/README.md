# Adjacent unsigned 64-bit inclusive sum tiles

Two adjacent four-lane tiles in one warp include their first operand at
rank zero. In each tile, addition first carries into the high word at the
final rank. Replacing only the rank-zero result with zero changes two
prefixes. Combining the tiles changes all four second-tile prefixes.

All three 768-byte GB10 records cover 24 inactive rows and 64 guards
across three schedules. Spark A gate 2025 supplied all three captures.

# Signed 64-bit exclusive minimum with equal low words

Four sparse coalesced lanes use operands whose low words all equal 0x55.
The first negative operand is selected over the earlier positive operand
at compact rank two, across eleven inactive lanes. It remains the minimum
at rank three. The last, smaller negative operand is excluded.

Both 768-byte GB10 records cover all 28 inactive rows and 64 guards across
three schedules. Unsigned ordering changes exactly two prefixes. The
checker rejects each substitution and guard damage on active and inactive
rows. Spark A gate 1753 supplied both captures.

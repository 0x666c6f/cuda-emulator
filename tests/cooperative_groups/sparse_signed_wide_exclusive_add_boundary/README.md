# Signed 64-bit exclusive sum reaching INT64_MAX

Four separated coalesced lanes exercise a carry from bit 31 into bit 32.
Physical lane 31 follows twelve inactive lanes and observes INT64_MAX at
compact rank three. Its own negative operand appears only in the inclusive
control. All subset sums are representable as signed 64-bit values.

Both 768-byte GB10 records cover all 28 inactive rows and 64 guards across
three schedules. Inclusive addition changes all four active prefixes.
Spark A gate 1716 supplied both captures. The installed replay rejects
each of the four inclusive-prefix substitutions separately.

# Signed 64-bit exclusive sum with negative-to-zero cancellation

Physical lane 3 supplies a negative value with upper-word bits. Lane 16
cancels it with an equal positive value. Lane 31 observes exact zero at
compact rank two after fourteen inactive lanes and excludes its own
negative operand. Gate 1668 already exercises cancellation from a positive
prefix. Gate 1687 exercises a nine-lane mixed-sign prefix.

Both 768-byte GB10 records cover all 29 inactive rows and 64 guards across
three schedules. Inclusive addition changes all three active prefixes.
Spark A gate 1705 supplied both captures. The installed replay rejects
each of the three inclusive-prefix substitutions separately.

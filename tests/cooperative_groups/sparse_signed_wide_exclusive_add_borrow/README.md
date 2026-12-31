# Low-word borrow between negative signed 64-bit prefixes

Lane 14 consumes a negative operand whose magnitude has low word eight.
The prior negative prefix has low word three, so the subtraction borrows
into the high word. Lane 30 observes the resulting negative prefix at
compact rank two after fifteen inactive lanes. It excludes its own
positive operand. All sums fit in signed 64 bits.

Both 768-byte GB10 records cover all 29 inactive rows and 64 guards across
three schedules. Inclusive addition changes all three active prefixes.
Spark A gate 1728 supplied both captures. The installed replay rejects
each of the three inclusive-prefix substitutions separately.

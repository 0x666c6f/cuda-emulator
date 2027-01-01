# Signed 64-bit exclusive maximum over negative and positive prefixes

Five noncontiguous lanes produce zero at rank zero and then two negative
prefixes. The negative values share an upper word, so the low word
determines which is larger. The following prefix selects a positive
operand. Lane 31 excludes its own larger positive value.

All three 768-byte GB10 records cover 27 inactive rows and 64 guards
across three schedules. Unsigned order changes two prefixes. Inclusive
selection changes four. Spark A gate 1806 supplied all three captures.

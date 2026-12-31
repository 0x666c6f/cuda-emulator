# Signed 64-bit exclusive sum over nine sparse coalesced lanes

A single warp places at least one inactive lane between every pair of
participating lanes. The last participant is physical lane 31 and compact
rank eight. Its prefix includes the eight preceding signed operands. The
running sum crosses the low-word boundary and zero in both directions.
Every intermediate sum fits in a signed 64-bit word.

The inclusive control changes all nine active prefixes. Both 768-byte
records check all 23 inactive rows and 64 guards across three scheduler
orders. The separate job 1668 fixture reaches a maximum group size of five.
Build this CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_exclusive_add_nine`.
Spark A GB10 gate 1687 supplied both captures. The replay compares every
byte and rejects each of the nine inclusive-prefix substitutions separately.

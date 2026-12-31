# Unsigned 64-bit exclusive maximum in sparse coalesced groups

Four masks select 4, 3, 5 and 1 lanes. Each participating record contains
its compact rank, group size and the unsigned maximum of earlier operands.
Rank zero returns zero. Each final operand in the three multi-lane groups
would raise the result if included. The singleton has an empty prefix.

Values cross the sign bit and preserve the upper word. The signed-order
control changes six prefixes. Both 3,072-byte records check 115 inactive
rows and 256 guards across three scheduler orders. Build the unchanged CUDA
probe with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_exclusive_max`.
CTest compares every record with the Spark A GB10 job 1446 captures and
checks both captures against CPU expectations.

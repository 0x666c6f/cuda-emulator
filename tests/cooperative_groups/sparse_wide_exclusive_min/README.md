# Unsigned 64-bit exclusive minimum in sparse coalesced groups

Four masks select 3, 5, 1 and 4 lanes. Each participating record contains
its compact rank, group size and the minimum of earlier operands. Rank
zero returns zero. The first group lowers a prefix while preserving the
upper word. Every final operand would lower the unsigned minimum if
included, except the singleton, which has an empty prefix.

The signed-order control changes five prefixes. Both 3,072-byte records
check 115 inactive rows and 256 guards across three scheduler orders.
Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_exclusive_min`.
CTest compares every record with the Spark A GB10 job 1433 captures and
checks both captures against CPU expectations.

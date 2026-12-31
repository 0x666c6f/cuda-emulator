# Unsigned 64-bit exclusive sum in sparse coalesced groups

Four masks select 4, 5, 3 and 1 lanes. Each participating record contains
its compact rank, group size and the unsigned sum of preceding operands.
The inputs exercise carries into the upper word and wraparound modulo
2^64, including a noninitial zero prefix. The first lane of each group
returns zero. Every last operand changes the result if included.

The inclusive sum control changes all 13 active prefixes. Both 3,072-byte
records check 115 inactive rows and 256 guards across three scheduler
orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_exclusive_add`.
CTest compares both records with the Spark A GB10 job 1551 captures
and checks those captures against CPU expectations.

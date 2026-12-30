# Signed 64-bit exclusive sum in sparse coalesced groups

Four masks select 4, 5, 2 and 1 lanes. Each participating record contains
its compact rank, group size and the signed sum of preceding operands.
The inputs cross the low-word boundary in both directions, cross zero
and cancel to a noninitial zero. Even the sum of absolute operand values
in each group fits in a signed 64-bit word. Rank zero returns zero, and
including the final operand in any group changes its output.

The signed inclusive sum control changes all 12 active prefixes. Both
3,072-byte records check 116 inactive rows and 256 guards across three
scheduler orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_exclusive_add`.
CTest compares both records with the Spark A GB10 job 1668 captures
and checks those captures against CPU expectations.

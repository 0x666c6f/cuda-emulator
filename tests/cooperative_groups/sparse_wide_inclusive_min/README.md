# Unsigned 64-bit inclusive minimum in sparse coalesced groups

Four masks select 3, 2, 6 and 1 lanes. Each participating record contains
its compact rank, group size and the unsigned minimum through its own
operand. Rank zero returns its operand, including in the singleton. The
final operand in each multi-lane group lowers the inclusive minimum and
keeps bits in the upper word.

The signed-order control changes seven prefixes. The exclusive scan control
changes nine. All three 3,072-byte records check 116 inactive rows and 256
guards across three scheduler orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_inclusive_min`.
CTest compares all three records with the Spark A GB10 job 1499 captures
and checks those captures against independent CPU expectations.

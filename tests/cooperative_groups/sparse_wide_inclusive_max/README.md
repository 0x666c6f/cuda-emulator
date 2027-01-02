# Unsigned 64-bit inclusive maximum in sparse coalesced groups

Four masks select 2, 5, 4 and 1 lanes. Each participating record contains
its compact rank, group size and the unsigned maximum through its own
operand. Rank zero returns its operand, including in the singleton. The
last operand in each multi-lane group raises its inclusive maximum.

The signed-order control changes seven prefixes. The exclusive scan control
changes nine. All three 3,072-byte records check 116 inactive rows and 256
guards across three scheduler orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_inclusive_max`.
CTest compares all three records with the Spark A GB10 job 1616 captures
and checks those captures against CPU expectations.

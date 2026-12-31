# Signed 64-bit exclusive XOR in sparse coalesced groups

Four masks select 5, 2, 4 and 1 lanes. Each participating record contains
its compact rank, group size and the XOR of preceding operands. Negative
operands share high bits, canceling the sign bit and producing two
noninitial zero prefixes. Rank zero returns zero, and including the last
operand in each group changes its output.

The signed inclusive XOR control changes all 12 active prefixes. Both
3,072-byte records check 116 inactive rows and 256 guards across three
scheduler orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_exclusive_xor`.
CTest compares both records with the Spark A GB10 job 1563 captures
and checks those captures against CPU expectations.

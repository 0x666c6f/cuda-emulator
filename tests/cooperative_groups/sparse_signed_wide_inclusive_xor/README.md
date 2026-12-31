# Signed 64-bit inclusive XOR in sparse coalesced groups

Four masks select 2, 4, 5 and 1 lanes. Each participating record contains
its compact rank, group size and the XOR through its own operand. The
operands use the sign bit and other upper-word bits. Three prefixes cancel
to zero. Rank zero returns its operand, including in the singleton.

The signed OR control changes eight prefixes. Both 3,072-byte records
check 116 inactive rows and 256 guards across three scheduler orders.
Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_inclusive_xor`.
CTest compares both records with the Spark A GB10 job 1527 captures
and checks those captures against CPU expectations.

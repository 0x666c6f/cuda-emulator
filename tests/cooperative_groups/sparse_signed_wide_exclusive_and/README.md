# Signed 64-bit exclusive AND in sparse coalesced groups

Four masks select 6, 3, 2 and 1 lanes. Each participating record contains
its compact rank, group size and the bitwise AND of preceding signed
operands. Rank zero returns zero. Rank one copies the first operand,
and later prefixes preserve or clear distinct upper-word bits, including
the sign bit. The last operand in each group changes
the result under an inclusive scan.

The signed inclusive AND control changes all 12 active prefixes. Both
3,072-byte records check 116 inactive rows and 256 guards across three
scheduler orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_exclusive_and`.
CTest compares both records with the Spark A GB10 job 1648 captures
and checks those captures against CPU expectations.

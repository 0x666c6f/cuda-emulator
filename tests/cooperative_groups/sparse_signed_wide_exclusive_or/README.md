# Signed 64-bit exclusive OR in sparse coalesced groups

Four masks select 3, 5, 2 and 1 lanes. Each participating record contains
its compact rank, group size and the OR of preceding signed operands.
Rank zero returns zero. Overlapping sign and low bits survive OR, and
disjoint bits set later appear in subsequent prefixes. The final operand
in each group would add bits if included.

Substituting signed exclusive XOR changes four prefixes. Both 3,072-byte
records check 117 inactive rows and 256 guards across three scheduler
orders. Build the unchanged CUDA probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_signed_wide_exclusive_or`.
CTest compares both records with the Spark A GB10 job 1604 captures
and checks those captures against CPU expectations.

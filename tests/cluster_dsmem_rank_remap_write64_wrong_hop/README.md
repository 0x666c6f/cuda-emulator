# Independently mapped eight-byte stores

A first remote mapping writes an aligned 64-bit value at byte offset 8.
Advancing that pointer to byte offset 32 and remapping it to the final
peer selects the second destination. Both rank permutations are
bijective. The high and low 32-bit words separately encode the writer
and hop.

The checker compares both exact stores and every untouched doubleword
after cluster synchronization. Each wrong-hop mode verifies the exact
alternate writers and rejects only that hop. The truncation control
models writing only the low 32 bits and verifies that the high word
retains its original destination tag. Both truncated stores are rejected
against the full-width reference.

Two grids of portable 2x2x2 clusters are tested directly and against a
relocated installed package. The relocated consumer replays the
128 block records captured on Spark A GB10 gate 1856, using CUDA 13.5
targeting sm_121a. It compares all 768 doublewords and 128 mapping flags
across the expected, wrong-hop and truncated-store modes.

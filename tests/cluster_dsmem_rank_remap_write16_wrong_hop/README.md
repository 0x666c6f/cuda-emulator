# Independently mapped halfword stores

The first remote pointer writes an aligned halfword at byte offset 4.
Advancing that pointer to byte offset 10 and remapping it to the final
peer selects the second destination. Both hops use bijective rank
permutations, with one writer per destination halfword. Both bytes of
each payload identify the writer and hop.

After cluster synchronization, each block checks both exact halfwords
and the ten untouched bytes in the seven-halfword region. Each wrong-hop
mode verifies the exact alternate writers and rejects only that hop.
Two grids of portable 2x2x2 clusters are tested directly and against a
relocated installed package. The relocated consumer replays the
96 block records captured on Spark A GB10 gate 1808, using CUDA 13.5
targeting sm_121a. It compares all 672 halfwords and 96 mapping flags
across the expected and two independent wrong-hop modes.

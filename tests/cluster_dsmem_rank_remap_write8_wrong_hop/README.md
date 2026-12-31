# Independent wrong-hop byte stores in distributed shared memory

The first remote pointer writes byte 3. Advancing that pointer to byte
10 and remapping it to the final peer selects the second destination.
Both hops use bijective rank permutations, so each destination byte
has one writer. Each payload identifies its writer and hop.

After cluster synchronization, each block checks both exact written
bytes and all ten untouched bytes. Each wrong-hop mode changes one
destination permutation, verifies the exact alternate writers and
rejects only that hop. Two grids of portable 2x2x2 clusters are tested
directly and with a relocated installed package. The relocated consumer
replays the 96 block records captured on Spark A GB10 gate 1791, using
CUDA 13.5 targeting sm_121a. It compares all 1,152 bytes and 96 mapping
flags across the expected and two independent wrong-hop modes.

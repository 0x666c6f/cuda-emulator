# Independently mapped four-byte stores

The first remote pointer writes an aligned 32-bit word at byte offset 4.
Advancing that pointer to byte offset 16 and remapping it to the final
peer selects the second destination. Both hops use bijective rank
permutations, with one writer per destination word. Each of the four
payload bytes carries a writer and hop tag.

After cluster synchronization, each block checks both exact words and
all 16 untouched bytes. Each wrong-hop mode verifies the exact alternate
writers and rejects only that hop. Two grids of portable 2x2x2 clusters
are tested directly and against a relocated installed package. The
relocated consumer replays the 96 block records captured on Spark A
GB10 gate 1825, using CUDA 13.5 targeting sm_121a. It compares all 576
words and 96 mapping flags across the expected and two wrong-hop modes.

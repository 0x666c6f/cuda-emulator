# Two-hop halfword reads at different shared-memory offsets

Each block initializes six distinct halfwords. The first remote read
uses slot 1 (byte offset 2). The second remaps a pointer advanced within
the first peer's shared-memory window to slot 4 (byte offset 8). Both
payloads and their adjacent guards identify the exact source block and
offset. The fixture also checks all six local halfwords per block.

The two wrong-hop controls independently select a different source rank
for one read, verify the exact alternate triplet and preserve the other
triplet. The direct and relocated tests use two grids of portable
2x2x2 clusters. The relocated consumer replays the 96 block records
captured on Spark A GB10 gate 1767 with CUDA 13.5 targeting sm_121a.
It compares 1,152 halfwords and 96 mapping flags, including both
wrong-hop modes.

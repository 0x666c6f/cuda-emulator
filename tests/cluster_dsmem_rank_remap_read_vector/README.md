# Independently mapped 16-byte vector loads

The fixture loads naturally aligned CUDA uint4 payloads at byte offsets
16 and 64. The final source is obtained by advancing and remapping the
first peer pointer. Each component identifies its source block, slot
and position.

The checker compares the four components of both remote payloads and
the surrounding guard vectors, as well as both local triplets. Each
wrong-peer control verifies the exact alternate source and preserves
the other hop. The truncation control reads x and y, supplies zero for
z and w, and rejects both incomplete vectors against the full-width
reference while still comparing the guards.

Direct and relocated tests use two grids of portable 2x2x2 clusters.
The relocated consumer replays the 128 block records captured on Spark A
GB10 gate 1920 using CUDA 13.5 targeting sm_121a. It compares all 6,144
component words and 128 mapping flags across four modes.

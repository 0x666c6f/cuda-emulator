# Two-hop aligned 64-bit shared-memory read

Spark A GB10 gate 1732 captured the expected route and three fault modes
on two grids of portable 2x2x2 clusters, with CUDA 13.5 targeting sm_121a.
The relocated installed consumer compares all 1,152 doublewords and
128 mapping flags against the captured block records.

Each of the two wrong-hop controls verifies 32 exact alternate triplets
and rejects only the affected hop. The truncation control checks the exact
low 32 bits of each remote payload and rejects all 64 narrowed reads.
Every mode compares the full-width guards and local words.

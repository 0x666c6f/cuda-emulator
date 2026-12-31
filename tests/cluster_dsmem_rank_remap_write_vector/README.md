# Independently mapped 16-byte vector stores

The fixture uses naturally aligned CUDA uint4 assignments at byte
offsets 16 and 64. The final destination is obtained by advancing and
remapping the first peer pointer. Both rank permutations are bijective,
with one writer per destination vector. Each component identifies its
writer, hop and position.

The checker compares all destination components and untouched vectors
after cluster synchronization. Each wrong-peer control changes only
one hop and checks the exact alternate writers. The partial-store
control writes x and y while preserving the original z and w. It checks
the full result against that model and rejects both incomplete vectors.

The test runs directly and against a relocated installed package. The
relocated consumer replays the 128 block records captured on Spark A
GB10 gate 1891 using CUDA 13.5 targeting sm_121a. It compares all 3,072
component words and 128 mapping flags across four modes.

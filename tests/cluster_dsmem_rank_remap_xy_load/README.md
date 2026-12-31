# Shared-memory loads after an X/Y transposition

Two `2x2x2` clusters run in each of two grids, tiled first along Y and then
along Z. Readers with unequal X and Y coordinates map the middle word of
their static shared array to a peer by flipping Z. They remap that peer by
swapping its X and Y coordinates. This selects a third block for each
active reader. The diagonal readers produce no remote observations.

Across the two grids, explicit host rank tables verify 16 final payloads,
16 intermediate payloads and 64 remote guards. The final local readbacks
verify all 96 local words across the 32 blocks. The wrong-axis control
swaps X and Z on the second mapping. It must return the exact alternate
payload, preserve the other checks and exit 1 with eight final-word
mismatches per grid.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_xy_load(_installed)?$'

Bit-exact GB10 capture and replay for the transposed load are pending.

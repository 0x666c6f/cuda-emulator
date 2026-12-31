# Shared-memory stores after an X/Y transposition

Two `2x2x2` clusters run in each of two grids, tiled first along Y and then
along Z. One writer in each cluster maps its static inbox to a peer by
flipping Z, remaps the resulting address by swapping X and Y, and stores
two words through the second mapping. The host checks fixed destination
ranks and reads back every word after the cluster barrier.

The grids cover 32 blocks, eight exact stores and 248 untouched words.
The wrong-axis control swaps X and Z in the second mapping and verifies
the exact alternate writes and four missed destination words per grid.
The intermediate inboxes, writer arrays, adjacent guards and other words
outside each route's destinations must remain intact.

With BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, run:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_xy_store(_installed)?$'

Bit-exact GB10 capture and replay for the transposed store are pending.

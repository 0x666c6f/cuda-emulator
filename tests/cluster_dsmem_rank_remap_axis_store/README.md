# Shared-memory stores after an X/Z transposition

Two `2x2x2` clusters run in each of two grids, tiled first along X and then
along Z. One writer in each cluster maps its static inbox to a peer by
flipping Y, remaps that peer by transposing X and Z, and stores two words.
The host checks the destination using fixed rank tables and verifies all
eight words in every block after the cluster barrier.

The grids cover 32 blocks, 8 exact destination writes and 248 untouched
words, including both intermediate inboxes and the writers' guards. The
control cycles the intermediate coordinates from XYZ to YZX. It must
confirm the exact alternate writes, leave all other words intact and
exit 1 for the four missed destination writes in each grid.

Run with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled:

    ctest --test-dir BUILD_DIR -R '^cluster_dsmem_rank_remap_axis_store(_installed)?$'

Bit-exact GB10 capture and replay for the transposed store are pending.

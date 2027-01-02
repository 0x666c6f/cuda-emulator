# Memory after the 3D in-bounds misaligned-X accesses of GB10 jobs 3627 and 3629

On a 3x2x3 `uint32_t` surface seeded with the words 0xB9zzyyxx, `probe.cu` makes ten accesses, one per process:
- 32-bit writes of 0xC0DE0321 and reads at x = 5 bytes, y = 1, z = 1, in Trap, default, Clamp and Zero modes;
- an aligned write and an aligned read at x = 4 bytes as controls.

A GB10 loses its context at a fault, so a parent process that never faults owns the memory. It is one 2 MiB allocation
with 0xE5 and 0x5E guards around the 64 KiB array window, and the parent compares every byte after each case process has
ended. `gb10_results.txt` holds the GB10 rows. Both runs were identical:
- All 8 misaligned accesses fail with cudaErrorMisalignedAddress (716).
- The 3 misaligned writes (Trap, default, Clamp) still leave 0xC0DE0321 in the texel that holds byte 5, texel (1,1,1).
  No other byte changes.
- The misaligned reads change nothing. The aligned write stores that texel, and the aligned read gives 0xB9010101.

`surface_3d_misaligned_write_after_installed` runs the same ten accesses from a relocated install on the seed words and
16-byte guards in a file mapped MAP_SHARED. After each process ends it requires:
- the stop for each GB10 error;
- the GB10 value for each read;
- the GB10 words and intact guards.

It also checks that the GB10 memory after the misaligned writes differs from the seed, so an emulator that stores
nothing before it stops fails.

The store is made only for what was measured: CUDA's surf3Dwrite of 4 bytes on 4-byte texels at an in-bounds offset one
past a texel start. Other misaligned forms, offsets, sizes and inline PTX still stop without a store. Their memory
after the fault is not measured.

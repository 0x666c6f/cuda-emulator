# Copies to and from CUDA arrays, and surface objects

The same sources run on a GB10 and on the emulator:

    nvcc -std=c++17 -arch=sm_121a tests/array_copies/copies.cu -o copies && ./copies
    nvcc -std=c++17 -arch=sm_121a tests/array_copies/surfaces.cu -o surfaces && ./surfaces

**`copies.cu`** calls the ten copy functions 14,400 times on eight arrays: lines, planes, a volume, layers and a cube, with texels of 1 to 16 bytes. Half of the calls fit. The others are just beside it: offsets behind the end, sizes that are too large or no whole texels, pitches that are too small, null pointers, every direction and two that do not exist. Each case takes the error, the last error, and all bytes of the array, of 64 KiB on the host and of 64 KiB on the device into one digest for each function (`copies.gb10.txt`). `./copies all` prints a line for each case. All 14,435 lines are the same.

**`surfaces.cu`** makes surface objects over nine arrays, fills them from a kernel, reads them back with two texels around in the modes zero and clamp, and tries what cannot be made (`surfaces.gb10.txt`).

The GB10 gave the same bytes in two and three runs. What it showed:

- Offsets and widths need not be whole texels. The bytes are copied as they are asked for.
- The order of the checks: nothing to copy is no error, also with a null array. Then the array (400), the pitch (12, only for more than one row), the direction (21), the pointer and the place (1).
- `cudaMemcpyToArray` and its like go over the end of a row in up to three pieces: the rest of the row, whole rows, and what is left. An error in a later piece leaves the ones before it done. Between arrays the source is checked as a whole first.
- An offset right behind a row means the start of the next one.
- A direction that does not exist is no error for these, and copies nothing. For the 2D functions it is error 21.
- `cudaCreateSurfaceObject` takes an array without `cudaArraySurfaceLoadStore`. What a kernel then gets is undefined, so the emulator stops there.
- `cudaGetSurfaceObjectResourceDesc` with a null pointer gives 101, and the flags of the description come back as 0.

`stops`: that surface, and a copy into a stream that records a graph. `faults`: four changes of the emulator, and all show.

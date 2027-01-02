# tld4 of layered 2D arrays and cubemaps: `tld4.{r,g,b,a}.{a2d,cube,acube}`

[gather.cu](gather.cu) reads with the PTX instruction `tld4` of layered 2D arrays, cubemaps and layered cubemaps, for which CUDA C has no function. `tld4` gives the four texels that a linear filter would blend, one channel of each. The arrays hold `float4` (read as `.f32`), `uchar4` read as normalized floats, `uint4` (`.u32`) and `short4` (`.s32`). The reads cover:

- **Layered 2D:** arrays of 5 by 5 texels and 3 layers, with the address modes clamp and border in texels and clamp, wrap, mirror and border with normalized coordinates. Layers -1 to 7, places inside, at the edges and outside.
- **Cubemaps:** 4 by 4 texels a face, one cube or three. Directions cover every face, its edges and its corners, with and without `seamlessCubemap`.

47,617 lines: the number, what is read, and the four words. The PTX sits behind `TLD4`, so the emulator ([replay.cpp](replay.cpp)) reads the same through `emu::read_texture` with `Shape::LayeredGather`, `Shape::CubeGather` and `Shape::LayeredCubeGather`. The PTX translator does not lower these forms yet; the handoff is in Shared/backlog/EMU-TEXTURE-PTX-FORMS-REMEASURE-01.

[gb10.txt.xz](gb10.txt.xz) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a gather.cu`), the same in two runs (gpuq 2859). What it shows:

- **Which texels:** those of a linear filter on the first level, whatever the filter of the object. They come in the order of `tex2Dgather`: (0, 1), (1, 1), (1, 0), (0, 0). A layer is clamped to the array.
- **Cube edges:** without `seamlessCubemap` a cube stays on its face. With it, the texels go over the edges as the filter's do.
- **Cube corners:** at a corner only three faces meet. The missing texel is then a blend of the other three, whatever the place: 85/256 of each beside it and 86/256 of the opposite one. For floats and normalized reads the blend goes through the filter. For whole numbers it is cut down (unsigned 32 bits) or rounded to the nearest (signed 16 bits). Other widths of whole numbers were not measured and stop with a message.

[check.py](check.py) asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 47,617 |
|---|---|
| The texels in the order of the filter, not of `tex2Dgather` (`replay order`) | 37,024 |
| Layers of a layered 2D array that wrap in place of being clamped (`replay layer`) | 6,144 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

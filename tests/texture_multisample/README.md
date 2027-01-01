# The multisample forms of PTX: `tex.2dms` and `tex.a2dms`

CUDA 13.5 has no way to make a multisample array: no flag of `cudaMalloc3DArray`, `cuArray3DCreate` or `cudaMallocMipmappedArray` asks for one, and no field of the resource or texture descriptors has a sample count. Still ptxas takes the 80 forms of `tex.2dms` and `tex.a2dms` (with `.base` or without, the five result types, offsets and the resident predicate), and a GB10 loads and runs them over the texture objects that CUDA does make.

[multisample.cu](multisample.cu) runs eight of the forms (`2dms.v4.f32`, `2dms.v4.u32` with the predicate, `2dms.v4.f16`, `2dms.v4.s32` with an offset, `a2dms.v4.f32`, `a2dms.v4.u32` with the predicate, `a2dms.v2.f16x2`, `a2dms.v4.f32` with an offset and the predicate) over 1,540 coordinates {c0, c1, c2, c3}: all of -1 to 5 with c0 of -1, 0, 1 and 3, and layers and samples far outside (up to 2^31 - 1 and down to -2^31). The texture objects it reads are over:

- 2D arrays of FP32 x 4 with each address mode, a linear filter and normalized coordinates, and of FP32, u8 x 4 as elements, normalized and sRGB, s16 x 2 normalized, s32 x 2 and FP16 x 4; the texels are words of many kinds of float (NaNs, subnormals, signed zeros, values that FP16 rounds);
- 1D, layered 1D, layered 2D, 3D, cubemap, layered cubemap and tex2Dgather arrays;
- mipmapped arrays of 2D (three levels and one), 1D, layered 2D, 3D and cubemaps;
- pitched and linear memory.

40,041 lines: the number, the texture, the coordinates and the words of the eight forms (the fifth word is the predicate, 5a5a5a5a where the form has none). [gb10.txt.xz](gb10.txt.xz) is the output of a GB10 (`sm_121a`, CUDA 13.5, built and run through gpuq with `Shared/fleet-ops/gb10-probe`, jobs 3124 and 3126, the same). What it shows:

- **Coordinates:** `tex.2dms` takes {sample, x, y, -}, and `tex.a2dms` {sample, layer, x, y}, as whole numbers.
- **The sample:** sample 0 gives the texel at (x, y) of the first level; every other sample gives 0.
- **The texel:** as a read without a filter would give it, in the read mode and the format of the object (normalized, sRGB and FP16 as other reads convert them). The filter, normalized coordinates, the address modes, the border color, the offset and the levels of a mipmapped array change nothing. The `.f16` forms round each word as FP32 to FP16, to nearest even.
- **Outside:** a place outside the level gives 0, in every address mode.
- **Layers:** a layered 2D array has its layers. A plain 1D or 2D array and pitched memory have layer 0 alone. An array for tex2Dgather and a mipmapped array of 1D or 2D take every layer below 2,048, and each reads as layer 0.
- **Nothing:** a 3D array, a cubemap, a layered cubemap, a layered 1D array and linear memory give 0.
- **The predicate** is always true.

The engine has these as `emu::read_multisample(object, sample, layer, x, y)` in emu/texture.h; a read through a resource view stops with a message. The PTX translator does not lower `tex.2dms` and `tex.a2dms` yet; [replay.cpp](replay.cpp) calls the engine where the PTX is, and rounds the `.f16` forms as emu/ptx_texture.h does. [check.py](check.py) asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 40,041 |
|---|---|
| every sample gives the texel (`replay sample`) | 8,364 |
| `tex.a2dms` takes {layer, sample, x, y} (`replay order`) | 845 |
| a place outside gives the nearest texel (`replay edge`) | 3,093 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

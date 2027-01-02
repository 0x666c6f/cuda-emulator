# Surface objects of the runtime, and the one table that the driver shares

`cudaCreateSurfaceObject`, `cudaDestroySurfaceObject` and `cudaGetSurfaceObjectResourceDesc` over CUDA arrays
([emu/surface_objects.cpp](../../emu/surface_objects.cpp)). On a GB10 the runtime and the driver share their surface
objects (gpuq gate 2709, two equal runs): an object of `cudaCreateSurfaceObject` is one of `cuSurfObjectCreate`. So the
three functions go through `emu::surface_objects` ([emu/surface_objects.h](../../emu/surface_objects.h)), which the
driver's functions use too, and which gives errors without recording them. The storage of an array comes from
`emu::view_array` of [emu/texture.h](../../emu/texture.h).

| Part | Holds |
|---|---|
| `replay` | [surfaces.cu](surfaces.cu): objects over nine arrays (line, planes of 1 to 16 bytes, volume, layers of lines and of planes, cube, layers of cubes), filled from a kernel and read back with two texels around in the modes zero and clamp, and the cases that are refused. All 36 lines of [surfaces.gb10.txt](surfaces.gb10.txt), which a GB10 gave in two runs (the capture of tests/array_copies in #912) |
| `identity` | [identity.cpp](identity.cpp): an object of the runtime is in the shared table with its description, one of the table works for the runtime and for a kernel, one destroyed on either side is gone on the other, and the table records no last error ([identity.txt](identity.txt)) |
| `stops` | a kernel that writes through an object over an array without `cudaArraySurfaceLoadStore` stops with its reason: a GB10 makes the object, and CUDA says nothing of its use |
| `faults` | five changes of surface_objects.cpp: flags that come back, no object without the flag, a destroy that leaves it, a table that records errors, layers as a volume. Each shows |

What a GB10 showed: `cudaCreateSurfaceObject` takes an array without `cudaArraySurfaceLoadStore`, a level of a mipmapped
array and flags in the description, which come back as 0. No array gives 400; a mipmapped array, linear memory, pitched
memory, a type that is none, no place and no description give 1. `cudaGetSurfaceObjectResourceDesc` with no place gives
101, and of 0 gives 1. `cudaDestroySurfaceObject` of 0 or of a name destroyed before gives 0.

# Texture objects

`emu/texture.cpp` reads CUDA arrays through texture objects as a GB10 does. Here an unchanged CUDA program, `capture.cu`,
makes 3,408 textures and reads each at 64 to 1,536 places. The GB10 ran it as nvcc's program, and its digests are in `golden.txt`. CTest
runs the same file on the emulator (`emulator.cpp` has the launch that the emulator lacks). Every digest must be equal.

| Cases of [cases.h](cases.h) | What they read |
|---|---|
| 0 to 2943 | Drawn at random: all 23 functions; 8, 16 and 32-bit integers, FP16 and FP32 with 1, 2 and 4 channels; all addressing and filter modes, normalized or not; layers; mipmaps with bias and clamps; borders; sRGB; seamless cubemaps, a third of the directions on edges and corners; coordinates in, at and far beyond the edges, NaN, infinities, subnormals |
| 2944 to 3135 | Coordinates at the steps of the weights and of the texel edges |
| 3136 to 3183 | Texels that are NaN, infinite, subnormal, signed zero or nearly overflow |
| 3184 to 3207 | Results as vectors of narrow types |
| 3208 to 3215 | Descriptions for which `cudaCreateTextureObject` must give the same error as CUDA |
| 3216 to 3311 | Floats and sRGB codes with exponents far apart, in volumes and between mipmap levels |
| 3312 to 3407 | Derivatives, over levels that show their number |

`check.py` also changes one digit of a digest and wants that to be noticed. The digests are those of one GB10 with driver and compiler of
CUDA 13.5. While the rules were worked out, 15 million more reads were compared without a difference. They are not in the tree.

## maxAnisotropy

`aniso.cu` makes every texture object with 24 values of `maxAnisotropy`: 0 to 17, 24, 32, 1000, 2^31 - 1, 2^31 and 2^32 - 1. Its 6,048 lines
in `aniso.txt` were the same in two runs on the GB10. A value that is refused, one that is cut to a largest one, and one that changes
nothing would give other lines, so `check.py aniso` also compares the values with each other, and with three made-up outcomes that must not pass:

- `cudaCreateTextureObject` takes every value, for every resource and filter. `cudaGetTextureObjectTextureDesc` gives it back as it was.
- A value is cut to 1, 2, 4, 6, 8, 10, 12 or 16. All values from 16 on read alike, also those with the highest bit set.
- `tex1DGrad`, `tex2DGrad`, `tex2DLayeredGrad` and the derivatives of cubemaps take that many samples at most, with either filter. For a
  footprint of L x 1 texels they are an even number, one texel apart around the middle, of 1/L each, and the outer two get the rest.
  This does not need mipmap levels: plain arrays and pitched memory have it too, also with coordinates in texels.
- `tex3DGrad` and `tex1DLayeredGrad` take one sample.
- Every read that names a level or takes one sample from derivatives has a steeper step between two levels, unless
  `disableTrilinearOptimization` is set: 3/2 times for 2 and 3, 7/4 times for 4 to 7, twice from 8 on. The guide does not say so.

The emulator gives the GB10's bits in 3,848 lines. The other 2,200 are reads that may take several samples: it does each in a process of
its own, which must stop with the name of what is missing. `check.py` counts the two apart, and holds the GB10's outcomes of both to the
rules above.

## Resource views

`views.cu` makes 4,109 views on the GB10, and the emulator must give the same error or the same words (`views.txt`): all 15 kinds of
resource, right and wrong sizes, all ranges of levels and layers and some beyond the array, all pairs of the 24 uncompressed formats in
both read modes with both filters. Two runs on the GB10 gave the same. It showed what CUDA's documentation does not say:

- `cudaResViewFormatNone` is refused. A view must name a format, also the array's own.
- The first layer of a layered cubemap is counted in faces, and the number of layers in cubes: the second cube is 6 to 6.
- A level beyond the array is the last one.
- A layer beyond the array is taken too, and reads other memory. The emulator stops instead, and `views.txt` only has `outside` for these 110.
- A view of linear or pitched memory is not looked at.
- A 32-bit integer format gives whole numbers in every read mode, and is filtered as such. An 8 or 16-bit one gives fractions, unless the
  array has integers of 8 or 16 bits and the read mode is the element type.

## Again

```sh
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/capture.cu -o capture && ./capture     # on a GB10
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/aniso.cu -o aniso && ./aniso         # the same
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/views.cu -o views && ./views         # the same
python3 -B tests/texture/falsify.py                                                    # 61 faults in the rules, each must be noticed
```

`refuse.cpp` shows that what is missing stops with its name, and what the calls answer. See [the limits](../../docs/CUDA_SCOPE.md#opt-in-texture-objects).

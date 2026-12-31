# Mipmap levels without normalized coordinates

CUDA 13.5 says of a mipmapped array that "`cudaTextureDesc::normalizedCoords` must be set to true" (`cudaCreateTextureObject` in `cuda_runtime_api.h`). A GB10 (`sm_121a`) takes a texture without
it all the same. [accept.cu](accept.cu) makes 120 textures of layered planes, 8 x 6 texels and three layers with texels of their own, with `normalizedCoords` 0, 1 and 2, each address mode and
filter, and has the answer of each call, the description that `cudaGetTextureObjectTextureDesc` gives back, and two digests of 1,024 reads: at places in shares of a side, and in texels.
`gb10.txt` has the lines of the GB10, the same in two runs.

- **Several levels, 0**: the answer is `cudaSuccess`, and 0 is given back. Coordinates are shares of a side all the same. Wrap and mirror act as clamp; clamp and border read as with 1.
- **A view of one of the levels** is alike: the levels of the array count, not those of the view.
- **One level, or an array without levels, 0**: coordinates are texels.
- **2** is 1, and is given back as 1.
- **22 refused calls**, 11 with 0 and 11 with 1: address mode, filters, read mode, `seamlessCubemap`, view, and no array. The error is the same with both, `cudaGetLastError` has it once, the
  object keeps what was in it, and a texture that was made before reads as before. No array is `cudaErrorInvalidResourceHandle`; the others are `cudaErrorInvalidValue`,
  `cudaErrorInvalidFilterSetting` or `cudaErrorInvalidNormSetting`.

Only layered planes were measured here. The emulator has the rule for each kind of mipmapped array.

[replay.cpp](replay.cpp) is the same program on the emulator, which before gave 52 of the 143 lines otherwise: 8 views of one level read texels, 40 textures gave 2 back, and 4 calls without an
array had another error. [check.py](check.py) wants all lines, and that `normalizedCoords` 1 for 0, and wrap for clamp, change the reads that they must and no others. [installed.py](installed.py)
does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_mip_unnormalized/accept.cu -o accept && ./accept > gb10.txt
```

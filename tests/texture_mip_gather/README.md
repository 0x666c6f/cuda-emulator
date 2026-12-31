# tex2Dgather of mipmapped arrays, on a GB10

CUDA 13.5 takes `cudaArrayTextureGather` for mipmapped arrays and says "the gather operations are performed only on the most detailed mipmap level" (`cudaMallocMipmappedArray` in
`cuda_runtime_api.h`). A GB10 (`sm_121a`) does that in all 132 lines of `gb10.txt`, the same in two runs, and so does the emulator.

- The first level is read, whatever the bias, the limits and the filters are.
- Through a resource view it is the first level of the view, and not that of the array. A lowest level of 1 does not move it either.
- The channels are those of a plain array, and one that is not there is 0.
- Two arrays made without `cudaArrayTextureGather`, one plain and one with six levels, gave the same as with it. CUDA does not promise that.

[mip_gather.cu](mip_gather.cu) makes 132 textures and reads each at the same 512 places for its size, from half a side before the texture to half a side after it. The value of a texel tells its level, channel
and place, so the output shows where each word comes from. [lines.h](lines.h) has the lines:

| Group | Lines | What it separates |
|---|---|---|
| `array`, `one level`, `levels` | 3 x 10 | The same reads of a plain array, of a mipmapped one with one level, and of one with two to six: five sizes, clamp and wrap. The first two are known |
| `level` | 36 | What moves the level of other reads: bias, limits, the filters between texels and between levels |
| `view` | 16 | A resource view that starts at level 0 to 3, with and without a lowest level of 1: whether the most detailed level is that of the view or of the array |
| `channel` | 48 | Channels 0 to 3 of texels with one, two and four, FP32 and integers, whole and through a view from level 1 |
| `no flag` | 2 | Arrays made without `cudaArrayTextureGather`, of which CUDA says nothing |

Each line has these fields:

| Field | |
|---|---|
| `made` | The errors of the array and of the texture object. If there is one, the line ends here |
| `levels`, `channels` | A bit for each level and channel that a word comes from |
| `none` | How many of the 2,048 words are 0, as for a channel that is not there |
| `odd` | How many are neither 0 nor a texel of this array |
| `digest` | All words, in the order x, y, z, w |

[replay.cpp](replay.cpp) is the same program on the emulator. [check.py](check.py) wants all 132 lines as in `gb10.txt`, and that three wrong textures show, each in as many lines of each group as it
must: one that starts a level later, one with the first level of the array instead of that of the view, and one with the next channel. An offset, which only PTX has, was not measured with several levels, so it stops with its
name. [installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off mip_gather.cu -o mip_gather && ./mip_gather > gb10.txt
ctest -R texture_mip_gather
```

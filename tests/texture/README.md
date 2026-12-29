# Texture objects

`emu/texture.cpp` reads CUDA arrays through texture objects as a GB10 does. Here an unchanged CUDA program, `capture.cu`,
makes 2,256 textures and reads each at 256 places. The GB10 ran it as nvcc's program, and its digests are in `golden.txt`. CTest
runs the same file on the emulator (`emulator.cpp` has the few calls that the emulator lacks) and compares.

| Cases of [cases.h](cases.h) | What they read |
|---|---|
| 0 to 1919 | Drawn at random: all 16 functions; 8, 16 and 32-bit integers, FP16 and FP32 with 1, 2 and 4 channels; all addressing and filter modes, normalized or not; layers; mipmaps with bias and clamps; borders; coordinates in, at and far beyond the edges, NaN, infinities, subnormals |
| 1920 to 2111 | Coordinates at the steps of the weights and of the texel edges |
| 2112 to 2159 | Texels that are NaN, infinite, subnormal, signed zero or nearly overflow |
| 2160 to 2183 | Results as vectors of narrow types |
| 2184 to 2191 | Descriptions for which `cudaCreateTextureObject` must give the same error as CUDA |
| 2192 to 2255 | The known gaps |

`check.py` wants the first 2,192 cases to be equal in every bit. It also changes one digit of a digest and wants that to be noticed.

## Known gaps

Two kinds of read are not always the GB10's. The last 64 cases go where they are frequent, and `check.py` lists the 33 of them that
differ, so a change in either direction fails.

| Read | Differs | By |
|---|---|---|
| Linear filter over an FP32 volume, texels with far-apart exponents | 62 of 24,576 | one last place in 54; at most 14, after cancellation |
| The same with FP16 | 46 of 24,576 | mostly one last place, at most 4 |
| Level that derivatives give, in 2D | 2 of 49,152 | 1 or 2 steps of 1/256 of a level |

A read between two mipmap levels blends floats in the same way, so it can miss too; how often was not measured apart. Reads of one level in one
and two dimensions, and all reads of integers, had no difference in over seven million.
The digests are those of one GB10 with driver and compiler of CUDA 13.5.

## Again

```sh
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/capture.cu -o capture && ./capture     # on a GB10
python3 -B tests/texture/falsify.py                                                    # 19 faults in the rules, each must be noticed
```

`refuse.cpp` shows that what is missing stops with its name, and what the calls answer. See [the limits](../../docs/CUDA_SCOPE.md#opt-in-texture-objects).

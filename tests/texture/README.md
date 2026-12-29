# Texture objects

`emu/texture.cpp` reads CUDA arrays through texture objects as a GB10 does. Here an unchanged CUDA program, `capture.cu`,
makes 3,408 textures and reads each at 64 to 1,536 places. The GB10 ran it as nvcc's program, and its digests are in `golden.txt`. CTest
runs the same file on the emulator (`emulator.cpp` has the few calls that the emulator lacks). Every digest must be equal.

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

## Again

```sh
nvcc -O2 -std=c++17 -arch=sm_121a tests/texture/capture.cu -o capture && ./capture     # on a GB10
python3 -B tests/texture/falsify.py                                                    # 34 faults in the rules, each must be noticed
```

`refuse.cpp` shows that what is missing stops with its name, and what the calls answer. See [the limits](../../docs/CUDA_SCOPE.md#opt-in-texture-objects).

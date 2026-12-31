# The border and smaller mipmap levels, read into 8 and 16 bits

`tex2DLod<T>`, `tex3DGrad<T>` and the other eight functions of their kind for lines, planes, volumes and layers can give 17 types of 8 and 16 bits. The [texture test](../texture/README.md) has 277 cases
in which they read without a filter from textures of two to seven levels, with `cudaAddressModeBorder` on some axis and a border color, 384 reads each. A GB10 (`sm_121a`, CUDA 13.5) gave the digests of
their words of 32 bits. There is no new capture.

An instruction always gives four words of 32 bits: for `tex2DLod<uchar2>` nvcc makes `tex.level.2d.v4.u32.f32` and stores the low bytes of the first two. So the words of the GB10 say what each
type must be. [replay.cpp](replay.cpp) reads each case into words, whose digest must be that of the GB10, and into all 17 types, which must have the low bits of these words. Of the reads, 31,708 give
the border where clamp gives a texel of a smaller level, and 43,931 give such a texel.

No other test reads into 8 or 16 bits with a level or derivatives. Faults that were put into `emu::take_texel` for these reads alone, the high bits, 0, or the next word, went unnoticed by all of them
and change all 277 cases here.

[check.py](check.py) also wants these to be noticed, by the exact number of types over all cases, 4,709 at most:

| Wrong | Types that show it |
|---|---|
| Clamp for border | 4,542, in all cases |
| A level less | 4,542, in all cases |
| A level more | 4,253, in 260 cases; the other 17 are at their last level |
| The nearest number that the type has (plain `char` taken as signed, as on x86-64) | 3,705, in all cases |
| The high bits | 4,709 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

# A linear filter at the first and last slice, on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 35 of them `tex3DLod` or `tex3DGrad` reads a volume with a linear filter
between texels and more slices than one in the second mipmap level, with texels that tell the slices apart. There is no new capture.

- 11 cases of 384 reads: six slices, then three, then one; FP16 texels and those of 8 and 16 bits as fractions, and wrap, clamp, mirror and border in depth.
- 24 cases of 1,536 reads: eight slices, then four, two and one, clamped, with four channels of FP32, FP16 or sRGB whose exponents are far apart, so that the last digits of the blend show.

Beyond the middle of the first slice clamp gives that slice alone, before it the first two are blended; the last slice is alike. Of the reads of smaller levels with no share of the first
level, 5,039 take the first slice alone and 14,046 the first and others, 4,975 the last alone and 14,105 the last and others. [replay.cpp](replay.cpp) finds that by changing these slices.

An installed and moved emulator gave four of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions. Here it gives all 35.

| Wrong | Cases that change |
|---|---|
| No filter between texels | all 35 |
| Each slice of the smaller levels one place on | all 35 |
| A level less | all 35 |
| A level more | 34. The other one is at its last level already |

[check.py](check.py) wants all of them to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with an emulator that is installed and moved.

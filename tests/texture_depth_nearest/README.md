# The nearest level of a volume in which the depth alone changes

`tex3DGrad` with derivatives along the depth alone, where the texture object takes the nearest level (`mipmapFilterMode` is `cudaFilterModePoint`). [nearest.cu](nearest.cu) reads volumes of
8x4x64, 64x16x8 and 5x33x19 texels, with all their mipmap levels. The longer derivative goes from 1/4 texel to 64 texels in 256 steps for each power of two, so that the level passes every half
between two levels, also by 127/256, 128/256 and 129/256. The limits of the level are 0 and 99, 0.7 and 2.6, 1.5 and 1.5, 0.5 and 2.5, or 127/256 and 2 127/256. All texels of level l are 256 l: a
read gives its level.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 2,048 for each of 15 lines; `WORD*N` stands for N alike. Two runs gave the same. A half goes up to the higher level, whether
the derivative or a limit gives it, and 1/256 less goes down.

No other texture test takes the nearest level of a volume in which the depth alone changes. Three faults that act only then went unnoticed by all of them, and are refused here:

| Fault in the engine | Words that differ, of 30,720 |
|---|---|
| The level is one more | 29,941 |
| The half goes down | 10,778 |
| 1/256 under the half goes up | 4,651 |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `width`: the derivatives are along the width | 12,999 |
| `open`: no limits | 15,882 |
| `less`, `more`: a level less, a level more | 8,796 and 8,971 |
| `under`, `over`: 1/256 of a level less, 1/256 more | 26 and 46 |
| `linear`: a blend of two levels | 28,893 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_depth_nearest/nearest.cu -o nearest && ./nearest > gb10.txt
```

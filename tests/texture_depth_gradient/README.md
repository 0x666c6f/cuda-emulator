# Derivatives along the depth of a volume alone

`tex3DGrad` gets the level from derivatives in all three directions. [depth.cu](depth.cu) has them along the depth alone, in volumes that are deepest, flattest, or neither: 8x4x64, 64x16x8 and
5x33x19 texels, with all their mipmap levels. The longer derivative goes from 2^-10 to 2^6, so that the level goes from under the first one to past the last. The limits of the level are 0 and 99,
0.7 and 2.6, 1.3 and 1.3, -3 and 1.6, or 2.4 and 99. All texels of level l are 256 l and both filters are linear: a read gives its level in 1/256.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 256 for each of 15 lines; `WORD*N` stands for N alike. Two runs gave the same. The level goes by the depth of the first level
only, is held between the two limits, and these are cut to 1/256: 0.7 is 179/256.

No other texture test has a volume in which the depth alone changes. Two faults that act only then went unnoticed by all of them, and are refused here:

| Fault in the engine | Words that differ, of 3,840 |
|---|---|
| Past the last level or the highest limit it is a level less | 1,723 |
| Under the first level or the lowest limit it is a level more | 1,518 |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `width`: the derivatives are along the width | 1,097 |
| `open`: no limits | 2,255 |
| `less`, `more`: a level less, a level more | 779 each |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_depth_gradient/depth.cu -o depth && ./depth > gb10.txt
```

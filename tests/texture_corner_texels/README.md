# The texel at the corner of a volume, from two mipmap levels or the nearest one

`tex3DLod` without a filter between texels takes one texel of a level. [texels.cu](texels.cu) reads volumes of 16x8x12 and 9x17x11 texels at the levels 0.375, 0.5 and 1.625, which blend two
levels, and takes the nearest level at 1. Of the eight reads at each of the eight corners six are past the edge on all three sides, one is on it and one inside. They are up to 31/64 of a texel of the
smaller level away, or up to 62/64, which is two texels of the larger level. The address mode is wrap, mirror, border or clamp on all sides, or another one on each side.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 64 for each of 48 lines. Two runs gave the same. A calculation of the texels from the address modes alone, without the
emulator, gave these words before the GB10 did.

Nine faults that act only past a corner, without a filter between texels, went unnoticed by all other texture tests, and are refused here. Each takes the texel one place away from the edge:

| Fault in the engine | Address mode | Words that differ, of 3,072 |
|---|---|---|
| In the smaller one of two levels | wrap, mirror, border | 294 each |
| In the smaller one of two levels | another one on each side | 588 |
| In the larger one of two levels | wrap, mirror | 161 each |
| In the nearest level | wrap, mirror, border | 98 each |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `corner`: the next corner along the width | 1,744 |
| `inside`: one texel of the smaller level away from the corner | 2,849 |
| `less`, `more`: a level less, a level more | 1,800 each |
| `linear`: eight texels in place of one | 2,018 |
| `clamp`: the texel at the edge for all address modes | 1,877, none where the mode is clamp |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_corner_texels/texels.cu -o texels && ./texels > gb10.txt
```

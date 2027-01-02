# Past the edge on one side of a volume alone, without a filter between texels

`tex3DLod` takes one texel of a level. [edge.cu](edge.cu) reads volumes of 16x8x12 and 9x17x11 texels where the place is past the edge along the width, the height or the depth alone, before the first
texel and after the last in turn, by less than two texels of the smaller level. The other two sides stay in range. The levels 0.375 and 1.625 blend two levels, and at 1 it is the nearest one. The
address mode of the side that is passed is wrap, mirror, border or clamp, and the other sides have another one.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 32 for each of 72 lines. Two runs gave the same. A calculation of the texels from the address modes alone, without the
emulator, gave these words before the GB10 did.

Two faults, in the smaller one of two levels with mirror where the depth alone is past the edge, went unnoticed by all other texture tests, and are refused here. Each takes the texel one place away:

| Fault in the engine | Words that differ, of 2,304 |
|---|---|
| Before the first slice | 49 |
| After the last slice, but not at a coordinate of exactly 1 | 58 |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `axis`: the address mode of that side is on the next one | 2,304 |
| `place`: the place on that side is on the next one | 2,304 |
| `clamp`: the texel at the edge for all address modes | 1,324, none where the mode is clamp |
| `less`, `more`: a level less, a level more | 1,728 each, none where the mode is border |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_one_edge/edge.cu -o edge && ./edge > gb10.txt
```

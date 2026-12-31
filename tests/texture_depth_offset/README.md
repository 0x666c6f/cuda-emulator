# An offset that takes a read past the depth of a volume, without a filter between texels

PTX can move a texture read by -8 to 7 texels, which C++ cannot. [offset.cu](offset.cu) has `tex.level.3d` with an offset along the depth alone, in volumes of 16x8x12 and 9x17x11 texels. The place
itself is in the volume; each of the 16 offsets leaves it there or takes it past the first or the last slice. The width and the height stay in range. The levels 0.375 and 1.625 blend two levels, and at
1 it is the nearest one. The address mode of the depth is wrap, mirror, border or clamp, and the other sides have another one.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 64 for each of 24 lines. Two runs gave the same. A calculation of the texels from the offset and the address modes alone, without
the emulator, gave these words before the GB10 did: the offset counts in slices of each level, before the address mode.

The only other test with offsets is [texture_modes](../texture_modes/README.md), and along the depth its offset is -1. Sixteen faults that act only where an offset leaves the depth went unnoticed by all
other texture tests, and are refused here:

| Fault in the engine | Address mode | Words that differ, of 1,536 |
|---|---|---|
| Smaller one of two levels, past the last slice: one slice away | each of the four | 89 or 90 each |
| Smaller one of two levels, past the first slice: one slice away | wrap, mirror, border | 100 to 102 each |
| Larger one of two levels, past the last slice: one slice away | each of the four | 54 each |
| Nearest level, past the last slice: one slice away | each of the four | 39 or 40 each |
| Smaller one of two levels: the offset has no effect | all | 584 |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `none`: no offset | 1,348 |
| `opposite`: the other way | 1,214 |
| `axis`: along the width | 1,438 |
| `coordinate`: the place moves by as many slices of the smaller level | 640, none in the nearest level, where both are the same |
| `clamp`: the slice at the edge for all address modes | 790, none where the mode is clamp |
| `less`, `more`: a level less, a level more | 1,408 and 1,325 |

[installed.py](installed.py) does the same with an emulator that is installed and moved. C++ has no offset, so [replay.cpp](replay.cpp) asks `emu::read_texture` for it.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_depth_offset/offset.cu -o offset && ./offset > gb10.txt
```

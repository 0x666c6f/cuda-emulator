# Offsets of -8 to -3 along the height of a volume, without a filter between texels

PTX can move a texture read by -8 to 7 texels, which C++ cannot. [texture_modes](../texture_modes/README.md) has offsets of -2 to 7 along the height, past both ends, in each level and for each address
mode. No test had -8 to -3, so an emulator that takes these as -2 passed them all. [offset.cu](offset.cu) has `tex.level.3d` with them, along the height alone, in volumes of 16x8x12 and 9x17x11
texels. The place itself is in the volume; the offset leaves it there or takes it past the first row. The width and the depth stay in range. The levels 0.375 and 1.625 blend two levels, and at 1 it is
the nearest one. The address mode of the height is wrap, mirror, border or clamp, and the other sides have another one.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 48 for each of 24 lines. Two runs gave the same. A calculation of the texels from the offset and the address modes alone, without
the emulator, gave these words before the GB10 did.

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change, of 1,152 |
|---|---|
| `shorter`: -2 for all offsets | 871 |
| `none`: no offset | 999 |
| `opposite`: the other way | 925 |
| `width`, `depth`: along that side | 1,120 and 1,150 |
| `coordinate`: the place moves by as many rows of the smaller level | 429, none in the nearest level, where both are the same |
| `clamp`: the row at the edge for all address modes | 703, none where the mode is clamp |
| `less`, `more`: a level less, a level more | 994 and 937 |

[installed.py](installed.py) does the same with an emulator that is installed and moved. C++ has no offset, so [replay.cpp](replay.cpp) asks `emu::read_texture` for it.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_height_offset/offset.cu -o offset && ./offset > gb10.txt
```

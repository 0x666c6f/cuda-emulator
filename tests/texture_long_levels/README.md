# Filtered reads of long textures and of their smaller levels

A linear filter mixes two neighbours by the place between them, and how finely that place is kept depends on the size of the level that is read: a level of 32,768 texels
keeps other digits than one of 1,024. `long_filter.txt` of the [texture test](../texture/README.md) has 1,472 digests from a GB10 (`sm_121a`, CUDA 13.5), of 1,024 reads
each, for lines, planes, layers and volumes with sides of up to 32,768 texels, with and without mipmaps. 168 of them read smaller levels alone. There is no new capture.

Only the test in the tree replayed them. Here an installed emulator that was moved gives them too, through CUDA's own `tex1DLod`, `tex2DLod`, `tex3DLod` and the rest.

These faults were put into `emu/texture.cpp` one at a time, on main 552cd6e8. No installed test of that commit noticed one of them:

| Fault in the engine | Lines that change here |
|---|---|
| Each level keeps the digits of the first one | 187 |
| Volumes: no more than 21 digits after the point in depth | 69 |
| Planes: no more than 21 digits | 40 |
| Lines: no more than 21 digits | 24 |
| Lines: wrap is clamp | 10 |
| Lines: mirror is clamp | 10 |

[check.py](check.py) wants four faults that need no change of the engine to be noticed, by the exact number of lines:

| Fault | Lines that change |
|---|---|
| `coarse`: places on smaller levels are cut to 21 digits first | 102, all with smaller levels |
| `point`: no filter | 1,043 |
| `clamp`: clamp for the other address modes | 877, none of them with clamp |
| `less`: a level less | 278, all with smaller levels |

[installed.py](installed.py) does the same with the moved package.

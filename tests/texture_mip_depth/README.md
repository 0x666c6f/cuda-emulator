# Clamping in depth, on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In seven of them `tex3DLod` or `tex3DGrad` reads a volume without a filter,
with `cudaAddressModeClamp` in depth and more slices than one in the second mipmap level: six slices, then three, then one. They are 384 reads each, with one channel (4 cases), two (2) and
four (1), up to 100 x 31 texels in a slice. There is no new capture.

A place before the first slice gives the first one of the level that is read, and a place after the last gives the last. 133 reads of a smaller level are before, 134 after and 466 between,
counted only where another slice has other texels and the first level has no share.

An installed and moved emulator gave two of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong textures below.

| Wrong | Cases that change |
|---|---|
| The border for clamp in depth | all 7 |
| Each slice of the smaller levels one place on | all 7 |
| A level more | all 7 |
| A level less | all 7 |

[check.py](check.py) wants all of them to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with an emulator that is installed and moved.

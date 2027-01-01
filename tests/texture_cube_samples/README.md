# Several samples on cubemaps

`texCubemapGrad` and `texCubemapLayeredGrad` with `maxAnisotropy` over 1, on whole cubemaps. [aniso_mixed_cube.cu](../texture/aniso_mixed_cube.cu) has 640 of them with 512 reads each, and
`aniso_mixed_cube.txt` the digests of a GB10 (`sm_121a`, CUDA 13.5): nine sides from 1 to 255, arrays (173) and mipmapped arrays (467), layers in 205, ten kinds of texels, `seamlessCubemap` in
313, a filter between texels in 323, 18 limits. There is no new capture.

An installed and moved emulator had such reads through resource views only, in `texture_filter_installed`. There the longest part of each direction is exactly 1 or -1, no part is NaN or infinite, and
derivatives stay in the plane of the face. Here directions have any length, and derivatives leave the face. An engine whose samples lie around a direction that was not divided by its longest
part passed all 1,000 lines of that test, and fails in 589 of these.

[check.py](check.py) wants all digests, and that wrong reads are noticed, in each third line (214), to save time:

| Wrong | Lines that change |
|---|---|
| The opposite face | all 214 |
| One sample | 190: all with more than two texels a side, and some of the others |
| Derivatives of half the size | 188: the same |
| Seamless and not, the other way round | 111: exactly those with a filter between texels |

[replay.cpp](replay.cpp) uses CUDA's own functions, and [installed.py](installed.py) does it with an emulator that is installed and moved.

# The border on smaller mipmap levels, without a filter

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 277 of them the filter mode is point, the texture has
two to seven mipmap levels, and at least one axis has `cudaAddressModeBorder`: 384 reads each with a level or derivatives, from lines, planes, volumes and layers, of
one channel (96 cases), two (82) and four (99). 148 take the nearest level, and 129 blend two. There is no new capture.

The border has one color on all levels, so a read of the border does not show its level. Each case therefore counts only with both: reads that give the border (44,246 in
all) and reads that give a texel of a smaller level and none of the first (43,931). Every case has some of each.

An installed and moved emulator gave 108 of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and nothing there puts another
level or the texel at the edge in their place. Here it gives all 277, through `tex1DLod`, `tex2DGrad` and the other eight functions of their kind.

[check.py](check.py) also wants wrong textures to be noticed:

| Wrong | Cases that change |
|---|---|
| Clamp for border: the texel at the edge | all 277 |
| A level less | all 277 |
| A level more | 260. The other 17 are at their last level already |

The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with the moved package.

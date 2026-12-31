# Mirroring on smaller mipmap levels, without a filter

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 97 of them the filter mode is point, the coordinates
are normalized, and an axis with `cudaAddressModeMirror` has two texels or more in the second mipmap level. With one texel left, mirror, wrap and clamp are the same. They
are 384 reads each with a level or derivatives, from lines, planes, volumes and layers of two to seven levels, with one channel (35 cases), two (34) and four (28). There is
no new capture.

In every case some reads give a texel of a smaller level that wrap would not, and take none of the first level: 3,335 in all. 91 of them, in 40 cases, are at the very edge,
exactly 1 or 3 sides from the start or 1 before it. Mirror has the last texel there, a second time, and wrap the first.

An installed and moved emulator gave 40 of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong
textures below. Here it gives all 97, through `tex1DLod`, `tex2DGrad` and the other eight functions of their kind.

| Wrong | Cases that change |
|---|---|
| Wrap for mirror | all 97 |
| Clamp for mirror | all 97 |
| A level less | all 97 |
| A level more | 93. The other four are at their last level already |

[check.py](check.py) wants all of them to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with the moved package.

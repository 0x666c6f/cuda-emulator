# Wrapping on smaller mipmap levels, without a filter

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 83 of them the filter mode is point, the coordinates
are normalized, and an axis with `cudaAddressModeWrap` has two texels or more in the second mipmap level. With one texel left, wrap, mirror and clamp are the same. They are
384 reads each with a level or derivatives, from lines, planes, volumes and layers of two to seven levels, with one channel (29 cases), two (21) and four (33). There is
no new capture.

In every case some reads leave the texture and wrap to a texel of a smaller level, and take none of the first: 5,189 in all. 70 of them, in 36 cases, are at the very
edge, where a coordinate is exactly 1, 2 or 3 sides from the start. Wrap has the first texel there, and clamp the last.

An installed and moved emulator gave 31 of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong
textures below. Here it gives all 83, through `tex1DLod`, `tex2DGrad` and the other eight functions of their kind.

| Wrong | Cases that change |
|---|---|
| Clamp for wrap | all 83 |
| Mirror for wrap | all 83 |
| A level less | all 83 |
| A level more | 81. The other two are at their last level already |

[check.py](check.py) wants all of them to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with the moved package.

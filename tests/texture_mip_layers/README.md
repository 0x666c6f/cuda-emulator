# Clamping in layers, on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 20 of them `tex1DLayeredLod`, `tex2DLayeredLod` or
`tex2DLayeredGrad` reads two to six layers without a filter and with normalized coordinates, and an axis with `cudaAddressModeClamp` has two texels or more in the second
mipmap level. They are 384 reads each, of two to six levels, with one channel (12 cases), two (2) and four (6). No case with `tex1DLayeredGrad` is like this. There is no
new capture.

In every case some reads leave the texture and give the texel at the edge of a smaller level where wrap would not, and take none of the first: 1,259 in all. 764 of them also ask
for a layer that is not there. A number under 0 and one past the end both give the last layer: the GB10 takes the number without a sign, and the nearest one that is there.

An installed and moved emulator gave ten of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong
reads below. Here it gives all 20.

| Wrong | Cases that change |
|---|---|
| Wrap for clamp | all 20 |
| The next layer | all 20 |
| A level less | all 20 |
| A level more | 18. The other two are at their last level already |

[check.py](check.py) wants all of them to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with the moved package.

# Between two mipmap levels of one layer

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 131 of them read two to six layers, or two or three layered
cubemaps, with a linear filter between mipmap levels: 384 reads each with `tex1DLayeredLod`, `tex2DLayeredLod`, `tex1DLayeredGrad`, `tex2DLayeredGrad` or
`texCubemapLayeredLod`, all twelve kinds of texels, with one channel (55 cases), two (35) and four (41), on two to seven levels. 95 have no filter between texels, 36 have
one. There is no new capture.

In every case some reads take texels of two levels, 18,914 in all: they change with the texels of the one level and with those of the other. Layers have texels of their own, so
6,988 of these reads differ on the next layer. The others ask for the last layer or one that is not there, which is the last again, or have the same result there.

An installed and moved emulator gave 53 of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong
reads below. Here it gives all 131.

[check.py](check.py) also wants that

- no read changes if the texels of all layers but its own do, on all levels;
- the nearest level in place of two, the next layer, half a level more, and half a level less each change all 131 cases.

The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with the moved package.

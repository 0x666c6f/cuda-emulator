# Between two mipmap levels of one face

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 143 of them read cubemaps with a linear filter between mipmap
levels: 384 reads each with `texCubemapLod` (45 cases), `texCubemapLayeredLod` (32), `texCubemapGrad` (33) or `texCubemapLayeredGrad` (33), all twelve kinds of texels, with
one channel (42), two (44) and four (57), on two to six levels. 103 have no filter between texels, 40 have one. There is no new capture.

In every case some reads take texels of two levels, 26,421 in all: they change with the texels of the one level and with those of the other. All but 19 of them differ if each face
has the texels of the next one.

[replay.cpp](replay.cpp) works out the face of each direction by itself: that of the largest part, and of z before y before x if two are alike. A direction with an infinite part goes to
the face of z, or to that of y if the infinite part is z. [check.py](check.py) wants that

- no read changes if the texels of all faces but its own do, on all levels, except in the 28 cases with `seamlessCubemap` and a filter between texels;
- in each of these 28 some reads near an edge blend two levels and two or three faces: 2,996 in all;
- the nearest level in place of two, the next face, half a level more, and half a level less each change all 143 cases.

An installed and moved emulator gave 55 of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong
textures. The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with the moved package.

# Derivatives on cubemaps with several channels and levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 90 of them read a cubemap of two or four channels and
two to six mipmap levels with `texCubemapGrad` or `texCubemapLayeredGrad`: 384 reads each, all twelve kinds of texels, 2 to 33 texels a side, one to three cubemaps. That
test runs in the build tree only. Here an emulator that is installed and moved gives the same digests, through CUDA's own names. There is no new capture.

Every texel has channels of its own, so 25,652 of the 34,560 reads take channels that differ from smaller levels only: they change if the texels of all smaller levels
do, and stay if those of the first do. 88 cases have such reads. The other reads take the first level too, or have the same number in x and y.

A third of the directions go to an edge or a corner of the cube, where two or three parts are alike and the GB10 takes one face: z before y before x. In the same 88 cases some of
them read smaller levels only and would differ on the next face: 5,394 reads, 3,657 of them in the 62 cases without a filter.

[check.py](check.py) also wants wrong textures to be noticed, with their digests worked out by the same emulator:

| Wrong | Cases that change |
|---|---|
| A level less | 89: all that read a smaller level |
| A level more | 83: the other seven are at their last level already |
| x and y swapped | all 90 |
| Each face has the texels of the next one | all 90 |

[installed.py](installed.py) does the same with the moved package. Derivatives with several samples (`maxAnisotropy` over 1) are not part of this.

# `texCubemap` and `texCubemapLayered` from an installed emulator

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 256 of them read cubemaps without naming a level: 128 with
`texCubemap` and 128 with `texCubemapLayered`, 384 reads each, of all twelve kinds of texels, with and without a filter, seamless or not, some from mipmaps. 34,787 reads name a
layer that is not there. There is no new capture.

These cases ran only in the tree, or through `emu::read_texture`, which passes over CUDA's own functions. The one installed test that calls the functions,
`texture_filter_installed`, has other textures. Faults that were put into the two functions, and what noticed them:

| Fault | That test | Here, of 256 cases |
|---|---|---|
| A layer under 0 is the first one, not the last | no | 92 |
| A layer over 2 is the first one | no | 92 |
| A direction to the face of -x goes to that of x | no | 256 |
| An infinite part of a direction is the largest number | no | 14 |
| A subnormal part of a direction counts | no | 1 |
| The layer is left out | yes | 92 |
| y and z change places | yes | 256 |

Here the installed emulator gives the digests of all 256. [check.py](check.py) also wants these to be noticed:

| Wrong | Cases that change |
|---|---|
| Each face has the texels of the next one | all 256, by reads of each of the six faces |
| Each cubemap has the texels of the next one | 92, all that have more than one |
| The first cubemap for a layer that is not there | 92 |
| No seamless filter | 49, all that have one |

`replay CASE` prints the words of a case, and `../texture/capture.cu` those of a GB10. [installed.py](installed.py) does the same as check.py with an emulator that is installed and moved.

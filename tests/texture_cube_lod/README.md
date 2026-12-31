# `texCubemapLod` and `texCubemapLayeredLod` from an installed emulator

The [texture test](../texture/README.md) has 256 cases of a GB10 (`sm_121a`, CUDA 13.5) with these two functions. 169 of them are here, 384 reads each: those without a filter
between mipmap levels, unless they have a seamless filter on smaller levels, and those with one level only. A third of the directions lie on an edge or a corner of the cube, and
23,500 reads name a layer that is not there. There is no new capture.

No installed test had these cases through CUDA's own functions. Faults that were put into the two functions, and the cases that change here:

| Fault | Installed tests before | `texCubemapLod`, of 82 | `texCubemapLayeredLod`, of 87 |
|---|---|---|---|
| A direction on the edge of x and y goes to x, not y | no | 82 | 87 |
| On the edge of x and z to x, not z | `texCubemapLayeredLod` only | 82 | 86 |
| On the edge of y and z to y, not z | no | 82 | 87 |
| At a corner to x, not z | no | 9 | 5 |
| An infinite part of a direction is the largest number | no | 0 | 6 |
| A subnormal part of a direction counts | no | 4 | 1 |
| A layer under 0 is the first one, not the last | no | | 70 |
| A layer over 2 is the first one | no | | 70 |

One read alone shows a subnormal part in `texCubemapLayeredLod`: 301 of case 65, with the direction -0x1.16c2p-133, 0x1.607p-4, 0x1.1f12p-1. It gives ffffaebe and 00003a85, and
with the fault fffff73b and 000071c2, the texel on the other side of the middle of the face.

The installed emulator gives the digests of all 169. [check.py](check.py) also wants these to be noticed:

| Wrong | Cases that change |
|---|---|
| Each face has the texels of the next one | all 169, by reads of each of the six faces |
| Each cubemap has the texels of the next one | 70, all that have more than one |
| The first cubemap for a layer that is not there | 70 |
| No seamless filter | 13, all that have one |
| A level more, a level less | 49 each, of 61 with several levels. In the others the limits of the texture leave one |

`replay CASE` prints the words of a case, and `../texture/capture.cu` those of a GB10. [installed.py](installed.py) does the same as check.py with an emulator that is installed and moved.

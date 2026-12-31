# Over the edges of seamless cubemaps, on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 38 of them read a mipmap level of a seamless cubemap with a filter between texels, and
no installed test had them through CUDA's own functions; `texture_modes_installed` has seven through `emu::read_texture`. There is no new capture.

- 24 cases with `texCubemapLod`, 1,536 reads each: eight texels a side, then four, two and one, with a filter between levels, and texels of FP32, FP16 or sRGB whose exponents are far apart, so
  that the last digits of the blend show.
- 14 cases of 384 reads with `texCubemapLayeredLod` (9), `texCubemapLayeredGrad` (4) and `texCubemapLod` (1): two to five levels, the nearest one, 2 to 33 texels a side, one to three cubemaps.

28,754 reads take texels of smaller levels alone, and 24,181 of these also take texels of another face: they change if the texels of all faces but their own do.
[replay.cpp](replay.cpp) works out the face of each direction by itself, and gives a digest of all words and one for each face.

| Wrong | Cases that change |
|---|---|
| Each face has the texels of the next one | all 38, on each of the six faces |
| No seamless filter: a read stays on its face | all 38 |
| A level less | all 38 |
| A level more | 34. The other four are at their last level already |

[check.py](check.py) wants the digests, and all of these to be noticed. The digests of the faces are not from the GB10; it has the same one for all words of each case.
The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with an emulator that is installed and moved.

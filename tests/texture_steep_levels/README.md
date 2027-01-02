# Derivatives that give a level far over the last one, with a bias that brings it back

A read with large derivatives asks for a level that the mipmap does not have. With a negative `mipmapLevelBias` the level can still lie between two that it has. A GB10
(`sm_121a`, CUDA 13.5) keeps the level as it is, also over 15, adds the bias, and only then takes the last level as the end.

[steep.cu](steep.cu) reads mipmaps of seven levels whose texels of level l are all 256 l, with both filters linear, so that a read gives its level in 1/256. The longer
derivative goes from 1 to 2^64, for levels from 6 to 70, and the bias is -9.5, -11.37, -13 or -14.5. [gb10.txt](gb10.txt) has every word of 1,024 reads for each bias and each
of `tex1DGrad`, `tex1DLayeredGrad`, `tex2DGrad`, `tex2DLayeredGrad` and `tex3DGrad`; `WORD*N` stands for N alike. Two runs gave the same. Cubemaps are not here: their
derivatives do not reach level 15.

No other texture test has derivatives that large with a negative bias, so that an engine that cuts the level to 15 before the bias went unnoticed.

[check.py](check.py) wants all 20,480 words, and these faults to be noticed in every line, by the exact number of words:

| Fault | Words that change, of 1,024 in a line |
|---|---|
| `early`: a level over 15 is 15 before the bias | 879 |
| `last`: a level over the last one is the last one before the bias | 889 to 970 |
| `less`: a level less | 111 or 112; 104 or 105 with the bias -14.5, which then ends at -15 as on a GB10 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_steep_levels/steep.cu -o steep && ./steep > gb10.txt
```

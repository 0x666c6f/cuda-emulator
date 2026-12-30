# Derivatives on large cubemaps

`texCubemapGrad` and `texCubemapLayeredGrad` on cubemaps with 8,191 to 32,768 texels a side, the largest that CUDA makes, with six levels. The emulator once stopped at
derivatives on a side over 16,384, because nothing had been measured there. `gb10.txt` has 48 digests of 1,024 reads from a GB10 (`sm_121a`, CUDA 13.5), the same in two
runs: without a filter, with one between levels, and with both. The rule for shorter sides holds for all of them: the derivatives count in texels of the first level,
with ten digits.

The reads go to the middle of each face, to places near its edges and corners, and to others between. Derivatives reach from a part of a texel to the opposite face. Each
level has values of its own, so a wrong level shows. Such a cubemap takes up to 9 GB on a GPU, but only squares of 48 texels around these places are written, and the
emulator takes memory when it is written: it uses under 200 MB.

[check.py](check.py) also wants that sides cut to 16,384 are noticed in all longer cubemaps and change no shorter one, that a side of 32,769 is refused, and that several
samples (`maxAnisotropy` over 1) still stop at sides over 8,192. [installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_cube_gradient/gradient.cu -o gradient && ./gradient > gb10.txt
```

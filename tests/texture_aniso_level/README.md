# Level bias, lowest and highest level

`mipmapLevelBias`, `minMipmapLevelClamp` and `maxMipmapLevelClamp` in reads of planes, layers and cubemaps: 640 lines with derivatives and several samples
(`maxAnisotropy` over 1), 320 with derivatives and one sample, and 640 with a level of their own. `gb10.txt` has a digest of 512 reads for each, the same in two
runs of [level.cu](level.cu) on a GB10 (`sm_121a`, CUDA 13.5). Three more captures of the first kind, with other seeds, agree too; the last two of them were made
after all rules were found.

- With several samples the bias and the limits do to the level what they do for one sample. The row of samples, its length and its steps stay as they are.
- The bias ends at 15 and -15. With `maxAnisotropy` over 1 the start of the steeper step is taken off before that. A NaN is 15.
- A lowest or highest level that is NaN is over all levels. If the lowest is over the highest, the lowest counts.
- A lowest level can make a row on a cube longer than two faces. With a seamless filter, what is beyond the next face is the last texel of that face.

[check.py](check.py) also asks for wrong levels: one more, no bias, no lowest and no highest level. Each must be noticed in all three kinds of read, and only in lines
that ask for it. [installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_aniso_level/level.cu -o level && ./level > gb10.txt
```

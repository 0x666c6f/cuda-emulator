# Offsets and whole coordinates

PTX can move a texture read by some texels, and can ask for a texel by whole numbers (`.s32` coordinates). C++ has neither, so only `emu::TextureRead` does.
[modes.cu](modes.cu) takes the first 1,200 cases of [the texture test](../texture/README.md), 384 reads each, in four ways: as C++ has it (1,200 cases),
with an offset (835), with whole coordinates (783) and with both (783). `gb10.txt` has a digest of the words for each. Two runs on one GB10 (`sm_121a`,
CUDA 13.5) gave the same, and so did an older capture by other PTX for the same reads.

| Read | On a GB10 |
|---|---|
| With an offset | It moves the texels in each mipmap level, and the address mode comes after. `tex.1d` is the row y = 0 of a plane, and an offset to the left also moves it to y = -1, which a border shows. `tld4` moves too |
| Whole coordinates, no level | One texel of the first level, without a filter or an address mode. Outside is 0, also for the layer |
| Whole coordinates, with a level | The same from that level, but outside gives the nearest texel and layer. A level that is not there gives 0. The bias and the limits of the levels do not count |
| Whole coordinates, with derivatives | The bits of the numbers are the coordinates in FP32 |
| Whole coordinates, `.1d` | 0 for each array. On linear memory it is `tex1Dfetch`, whose 53 cases `check.py` also reads this way |

These stop with their name, as nothing was measured: offsets under -8 or over 7, offsets on linear memory or cubemaps, whole coordinates for cubemaps and `tld4`,
offsets in derivatives with `maxAnisotropy` over 1, and both through a resource view. Along each side of a volume alone, -9 and 8 stop, and -8 and 7 give their texel. The offsets here are 3 or -2 in x, -2 to 7 in y, and -1 in z. No side is over 100.

[check.py](check.py) wants every digest from [replay.cpp](replay.cpp), and that seven wrong ways to ask are noticed: the next texel, swapped sides, whole numbers
as FP32 coordinates, and an offset that is missing, opposite, in x alone, or added to the coordinate. [installed.py](installed.py) does the same with an
emulator that is installed, moved, and used from there.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_modes/modes.cu -o modes && ./modes > gb10.txt
```

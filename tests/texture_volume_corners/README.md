# Reads around the corners of a volume, blended from two mipmap levels

`tex3DLod` with a linear filter between texels and between levels blends eight texels in each of two levels. Around a corner of the volume these lie across the edge on all three sides.
[corners.cu](corners.cu) reads volumes of 16x8x12 and 9x17x11 texels at the levels 0.375, 0.5 and 1.625, eight times around each of the eight corners: up to 15/64 of a texel of the smaller level
away, so that the edge is crossed in both levels, or up to 30/64. The address mode is wrap, mirror, border or clamp on all sides, or another one on each side.

[gb10.txt](gb10.txt) has every word of a GB10 (`sm_121a`, CUDA 13.5), 64 for each of 36 lines. Two runs gave the same.

No other texture test blends two levels around a corner with wrap, mirror or border on all three sides. Four faults that act only then went unnoticed by all of them, and are refused here:

| Fault in the engine, in the smaller level at a corner of the volume | Words that differ, of 2,304 |
|---|---|
| Wrap: all eight texels one place away from the edge | 384 |
| Wrap: the last of the eight texels one place away from the edge | 378 |
| Mirror: all eight texels one place away from the edge | 384 |
| Border: the texels of the volume one place away from the edge | 378 |

[check.py](check.py) wants all words, and these faults to be noticed, by the exact number of words in each line:

| Fault | Words that change |
|---|---|
| `inside`: one texel of the smaller level away from the corner | 2,304 |
| `less`, `more`: a level less, a level more | 2,298 and 2,304 |
| `nearest`: one level in place of two | 2,298 |
| `point`: one texel in place of eight | 1,858 |
| `clamp`: the texel at the edge for all address modes | 1,641, none where the mode is clamp |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_volume_corners/corners.cu -o corners && ./corners > gb10.txt
```

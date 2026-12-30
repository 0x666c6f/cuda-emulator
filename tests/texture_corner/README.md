# Corners of seamless cubemaps

At a corner of a cubemap only three faces meet, so that one of the four texels of a linear filter is missing. `corner.cu` reads there, on a GB10 with `texCubemapLod`: 576 directions,
on cubemaps of FP32 and of FP16, with each of the six faces marked in turn. The marked face has NaN in x, a number of its own for each texel in y, and infinity in z and w; in w the
face after it has minus infinity. `gb10.txt.xz` has all 27,648 words, the same in two runs.

- The first 288 directions have one coordinate exactly in the middle of the last texel, so that texels of the corner have no weight. An older capture had these reads too, in FP32, and
  noted only whether a result was NaN: its 1,728 answers follow from the words.
- In the other 288 both coordinates are beyond the last middle, and the missing texel has a weight.

**The rule.** The weight of the missing texel goes to the other three in equal parts, and what is left over by one to the opposite texel, by two to the other two. A NaN or an infinity
in one of these three shows, also if that texel has no weight. NaN is `7fffffff`, or `7fffe000` from FP16, whatever its bits were.

`check.py` compares the emulator with the words, and `reference.cpp`, which finds the texels from their places in space and has nothing of the emulator. Five wrong blends of the
reference must be noticed. The first, which leaves out a texel without a weight, is what the emulator once did.

`installed.py` does the same with an emulator that is installed, moved to another place, and used from there. No header may come from the source tree.

```sh
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_corner/corner.cu -o corner && ./corner     # on a GB10
```

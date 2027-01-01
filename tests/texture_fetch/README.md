# tex1Dfetch

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. 128 of them read linear memory with `tex1Dfetch`: 384 reads each, from 1 to 300
texels of one, two and four channels, of all twelve kinds, as whole numbers, floating-point numbers and fractions. There is no new capture.

No other test of an installed emulator on main calls `tex1Dfetch`. `texture_modes_installed` has such reads through `emu::read_texture`, and so passes with any fault in the function itself.

A place outside gives 0 in all four words: 1,769 reads are before the first texel, and 2,241 after the last.

[check.py](check.py) wants all digests, these zeros, and that wrong reads are noticed:

| Wrong | Cases that change |
|---|---|
| The next texel | all 128 |
| The nearest texel for a place outside | all 128 |
| Fractions for whole numbers, and whole numbers for fractions | all 90 with 8 or 16-bit integers |

The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with an emulator that is installed and moved.

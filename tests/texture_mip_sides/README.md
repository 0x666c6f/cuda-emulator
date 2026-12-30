# A linear filter in volumes with one slice on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 49 of them `tex3DLod` or `tex3DGrad` reads a volume of one to three slices, so
that its smaller levels have one, with a linear filter between texels: 384 reads each, two to six levels, 1 to 100 texels wide and up to 31 high, one, two and four channels, all four address
modes in x and in y. 21 have normalized coordinates. There is no new capture.

Volumes with more slices are another test. It has no case that is normalized with wrap in y; here are four, two of them with more rows than one on a smaller level (1136 and 2918).

Of the reads that take a smaller level alone, 6,988 take a texel of its first or last row or column, where the address mode counts, and 7,306 take none. [replay.cpp](replay.cpp) finds that by changing
these texels, and has a digest for both kinds. These two are not from the GB10; it has the same digest for all words of each case.

| Wrong | Cases that change |
|---|---|
| No filter between texels | all 49 |
| A level less | all 49 |
| A level more | 47. The other two are at their last level already |
| Another address mode in y: wrap for clamp, and clamp for all others | 25, by 4,455 reads. Without normalized coordinates wrap and mirror are clamp all the same |

[check.py](check.py) wants the digests, and all of these to be noticed. The words of each case lie between two guards of 1,024 words, which must stay as they were.
[installed.py](installed.py) does the same with an emulator that is installed and moved.

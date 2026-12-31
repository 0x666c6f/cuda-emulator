# The step from one mipmap level to the next, without a filter

With `cudaFilterModePoint` between levels a read takes one level. At a level of exactly 0.5, 1.5 or 2.5 a GB10 (`sm_121a`, CUDA 13.5) takes the one after it. The
[texture test](../texture/README.md) has the evidence: `views.cu` reads mipmapped arrays at levels in steps of one half, and `views.txt` has the digests of the GB10. There is no new capture.

353 lines have such reads without a filter, 238,052 of them, from lines, planes, volumes, layers and cubemaps with three or four levels, whole and through views of some levels.
An installed and moved emulator did not run them before, and the coordinates of `texture_modes_installed` have no level at exactly one half: an engine that rounds a half to the even level passed all 3,601 digests there.

[replay.cpp](replay.cpp) gives all 4,109 lines of `views.cu` through CUDA's own functions, and reads each of the 353 lines twice more:

| Level in place of the half | Lines |
|---|---|
| The one after it | The digest of the GB10 in all 353: this is the level that is read |
| The one before it | Another digest in 296, by 99,678 reads: 48,008 at 0.5, 43,480 at 1.5 and 8,190 at 2.5. The other 57 are views with one level |

[check.py](check.py) wants all of that. The words of each line lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with an emulator that is installed and moved.
An engine that takes the level before a half and one that takes the even level are refused, each by at least 296 lines.

# Relocatable width-512 normalization replay

This standalone fixture installs its CPU replay executable, exact-fraction
reference and frozen GB10 vectors together. It was checked with fresh
Debug and Release cuda-emulator installs. Both the emulator package and the replay package were relocated before use.

The installed reference regenerates the frozen inputs and exact expected
words in a temporary directory. The replay compares all 33 trace records
against the exact reference and retained Spark A GB10 job 454. It covers
264 warp partials, 66 root factors and 33,792 final BF16 words. Four actual
reversed-warp substitutions must fail at the first partial while retaining
identical block sums, root factors and BF16 words.

From the source root on little-endian Linux with GCC, CMake, Make, Python 3
and ripgrep, run

```sh
bash tests/normalization_width512/run.sh "$PWD" /path/to/new-results
```

This installs both build modes, checks their packages, and verifies that the
standalone consumers use the relocated emulator headers and libraries. It
then installs and moves each replay bundle. To rerun entirely from an
installed bundle, invoke its `share/normalization-width512/run-installed.sh`.
All replay checks run on CPU.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

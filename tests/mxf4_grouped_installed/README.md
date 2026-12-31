# Installed MXFP4 grouped sum replay

The standalone consumer calls the installed grouped MXFP4 warp API. It
compares all 786,432 raw FP32 output words from three retained GB10 captures.
Every NaN must match its original bits. The archive embeds the authenticated
inputs and output words for each capture, with their original SHA-256 digests.

From the repository root on little-endian Linux with CMake, Make, GCC,
Python 3 and ripgrep, run

```sh
bash tests/mxf4_grouped_installed/run.sh "$PWD" /path/to/new-results
```

The driver builds and installs separate Debug and Release packages. The
fault control also builds and installs a private emulator copy whose
all-zero product halves participate in choosing the common exponent.
The control must produce the independently recorded differences in the
second and third captures. The first capture is a neutral control.

The expected fault differences are 4,467 in the second capture and 38,496
in the third. The nominal checker must reject the fault in both captures
in each build mode. The production tree and installed nominal packages are
used as provided. The fault is built in a private copy under the results
directory.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

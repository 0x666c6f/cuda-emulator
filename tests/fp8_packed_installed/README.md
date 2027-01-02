# Installed packed FP8 and UE8M0 replay

The standalone consumer verifies the six packed E4M3/E5M2 conversion forms
and nine UE8M0 forms from the retained #180 GB10 captures. The archive
includes authenticated raw output captures and the original deterministic
input generators. Comparison keeps the full word intact, including NaN
bits and both packed lanes.

From the repository root on little-endian Linux with GCC, CMake, Make,
Python 3 and ripgrep, run

```sh
bash tests/fp8_packed_installed/run.sh "$PWD" /path/to/new-results
```

The driver builds and installs separate Debug and Release packages, then
builds the standalone consumers against their installed headers. Each
configuration also builds a control that reverses both lanes at the output
of each conversion. It checks every reversed word against the reversed
GB10 word and requires a detectable difference in each of the 15 forms.
All replay work runs on CPU.

| Capture | Raw words per build | Lane-swap differences |
| --- | ---: | ---: |
| E4M3 and E5M2 | 402,108 | 401,560 |
| UE8M0 | 1,138,912 | 1,134,448 |

The fixture covers FP32 and FP16 narrowing and FP16 expansion in both FP8
formats. UE8M0 covers FP32 and BF16 narrowing in two rounding modes with
and without finite saturation, plus BF16 expansion.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

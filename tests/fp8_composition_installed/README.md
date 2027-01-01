# Installed R0633-I packed E4M3 composition replay

The standalone consumer uses the installed emulator to convert FP32 pairs
to E4M3, pack the A/B warp fragments and run block-scaled MMA. It compares
the retained six-warp GB10 capture with the installed outputs and runs
the original independent oracle. The capture contains 768 A words,
384 B words and 768 final D words. The input and capture hashes are checked
before use.

The negative test substitutes the captured common-K-exchange case into
the nominal dense case. The ordinary installed comparison must identify
128 A and 64 B fragment differences with zero final D differences. The
substitution exchanges adjacent K positions in both operands.

On little-endian Linux, with CMake, GCC, Python 3 and ripgrep, run

```sh
bash run.sh "$fresh_results" "$debug_install" "$release_install"
```

The driver builds two new consumers against the supplied installed
packages. The complete fixture and capture are included. Replay runs on CPU.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

# Installed nonfused FP32 pair replay

The standalone consumer calls the eight installed `__fadd2_*` and
`__fmul2_*` functions in both lanes. It checks round-to-nearest-even,
toward zero, downward and upward across all 65,536 retained GB10 input rows.
The raw output words must agree with the original capture and the independent
integer rounding oracle. The capture comparison preserves signed zeros and
subnormals.

The kit includes only the input operands and output columns for the nonfused
operations. `extract.py` reproduces the compressed fixtures from the original
`small_pairs` input and GB10 output files. The checker verifies the original
per-function GB10 hashes before using the captured words.

From the repository root on little-endian Linux with GCC, CMake, Make,
Python 3 and ripgrep, install fresh Debug and Release packages. The standalone
replay compares all 1,048,576 packed-lane output words per build.

```sh
for mode in Debug Release; do
  cmake -S . -B "build-$mode" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "build-$mode" --parallel
  cmake --install "build-$mode" --prefix "$PWD/prefix-$mode"
  python3 -IB tools/check_core.py --package "$PWD/prefix-$mode"
done
bash tests/fp32_pair_nonfused/run.sh ./fresh-results "$PWD/prefix-Debug" "$PWD/prefix-Release"
```

The fault arm flips just the sign bit of lane `y` on row 6 of the
round-to-nearest multiplication. The checker requires exactly that one
mismatch, where a captured negative zero became positive zero.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

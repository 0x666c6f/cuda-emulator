# Installed mixed-lane FP32 fused replay

The 10,000 paired inputs come from GB10 job 368 on CUDA 13.5.79. One lane
is an exact midpoint and the other exercises cancellation or underflow.
The capture covers both lane orders and the four rounding modes. It was
checked against an independent exact-fraction model.

The nominal CTest compares all 80,000 FP32 words directly with the retained
capture. Separate multiply and add, and swapping the output lanes, must
reproduce their respective GB10 digests and differ from the fused words.
The installed-package driver also injects both errors into private copies
of the installed FP32 pair header. It requires the nominal CTest to reject
the split-rounding fault in 14,200 words and the lane-swap fault in 80,000.

From the repository root, use a C++17 compiler, CMake, Make, Python 3.10
or later, and ripgrep. Build both configurations and run the standalone
consumer using the fresh packages.

```sh
for mode in Debug Release; do
  cmake -S . -B "build-$mode" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "build-$mode" --parallel
  cmake --install "build-$mode" --prefix "$PWD/prefix-$mode"
  python3 -IB tools/check_core.py --package "$PWD/prefix-$mode"
  bash tests/fp32_pair_fused/replay-installed.sh "$PWD/prefix-$mode" "$mode" "$PWD/replay-$mode"
done
```

With a compatible installed emulator package, use just the final command.
The replay runs on CPU and requires no compiler translation of CUDA code.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

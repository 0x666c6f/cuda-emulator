# Installed FP16 and BF16 fused-operation replay

The standalone consumer tests the explicit CUDA `__hfma` and `__hfma2`
intrinsics and explicit round-to-nearest multiply and add. It compares raw
words from the installed package against retained GB10 captures and
independent integer or exact-fraction references.

| Corpus | FP16 | BF16 | Deliberate split changes |
| --- | ---: | ---: | --- |
| General captures | 131,072 records | 131,072 records | FP16 6,096 scalar and 8,541 packed, BF16 4,541 scalar and 5,436 packed |
| Signed-zero and subnormal capture, job 385 | 162,128 words | 147,792 words | FP16 7,896 words, BF16 4,312 words |

The general corpus reuses the established input generator, digests and integer
oracle in `tests/half`. The boundary replay also tests substituting fused
arithmetic in the split positions. In each format the typed intrinsic calls
and the substituted paths are checked separately.

The compiler's treatment of operator expressions is covered by the contraction
section of [CUDA_SCOPE.md](../../docs/CUDA_SCOPE.md). This fixture exercises
explicit intrinsics. The general capture's original contraction and FTZ flags
are unavailable. The boundary capture compiled for `sm_121a` with
`-fmad=false --ftz=false`, using explicit fused and separately rounded calls.

From the repository root on little-endian Linux, with CMake, a C++ compiler,
Python 3 and `sha256sum`, run

```sh
for mode in Debug Release; do
  cmake -S . -B "build-$mode" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "build-$mode" --parallel
  cmake --install "build-$mode" --prefix "$PWD/prefix-$mode"
  python3 -IB tools/check_core.py --package "$PWD/prefix-$mode"
  cmake -S tests/fmad_explicit -B "consumer-$mode" \
    -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$PWD/prefix-$mode"
  cmake --build "consumer-$mode"
  ctest --test-dir "consumer-$mode" --output-on-failure --no-tests=error -V
done
```

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).

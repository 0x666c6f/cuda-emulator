# Vision product prefix on the CPU emulator

This manual test takes one shape and two epilogues from Sparkplug
`crates/sparkplug-cuda/tests/vision.rs`, `product` and `products` (lines 89–143)
at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`,
blob `253cc50a368b28485ed1cbf6aa0a5daba063442f`. It uses synthetic inputs
and a standalone kernel. It does not run the Rust test, the production kernel
or a device, and earns no coverage or parity credit.

Run from the repository root on little-endian Linux with GNU C++17 and
Python 3.8 or newer. Use a fresh sibling directory.

```sh
mkdir ../build || exit 1
export TMPDIR="$PWD/../build" CARGO_TARGET_DIR="$PWD/../build/target" CARGO_BUILD_JOBS=1 MAKEFLAGS=-j1 OMP_NUM_THREADS=1
nice -n 15 timeout -k 2s 90s sh -ec '
  g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing \
    -U_FORTIFY_SOURCE -fno-extern-tls-init -Iemu -Iemu/include \
    emu/api.cpp emu/cuda_emu.cpp tests/vision_prefix/launch.cpp -o ../build/vision_prefix
  python3 -B tests/vision_prefix/check.py ../build/vision_prefix
'
```

Each grid has 127 blocks or the first 43 (127 divided by three, rounded
up). One block handles one input row. Lanes 0–23 of a warp each dot 40
FP32 values with a row of registered BF16 weights, expanded by shifting
the bits. NONE overwrites a sentinel. ADD reads the residual from the same
FP32 output word it then overwrites.

The Python checker predicts bytes using integer sums in units of 1/512.
The absolute numerator of any partial sum including the residual is at most
`40 * 30 * 15 + 32 * 23 = 18736`. All operations are exact in FP32.
The first product has odd numerator and the rest have even numerators,
so every ADD must change its initial word.

- Eight clean grids must match the oracle. Repeat both sizes in each mode
  from identical input bytes and compare bits. The prefix must equal the
  first 1,032 words of the corresponding full result.
- Only active input rows are supplied. Keep all input and weight bytes,
  both 128-byte guards per buffer and the 2,016 inactive output words of
  each prefix unchanged. The full output allocation exposes stray tail writes.
- On a ninth grid, start from the ADD prefix buffers and omit the residual.
  Require exactly the NONE result in all 1,032 active words, each different
  from ADD. The tail must still hold the original residuals. Any other
  mismatch or child failure fails the check.

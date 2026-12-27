# Synthetic vision::norms launches

This CPU fixture tests a standalone row RMS normalization kernel. It exercises
the emulator's grid, FP32 operations, XOR shuffles, shared memory, barriers and
registered weight loads. BF16 expansion uses a local bit shift. Division and
`sqrtf` use the host. This fixture establishes no consumer or device parity.

Use little-endian Linux, GNU C++17, glibc and Python 3.8 or newer. From the
repository root, build in a fresh directory and run the checker.

```sh
out=$(mktemp -d) &&
nice -n 15 g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing \
  -U_FORTIFY_SOURCE -fno-extern-tls-init -Iemu -Iemu/include \
  emu/api.cpp emu/cuda_emu.cpp tests/vision_norms/launch.cpp -o "$out/norms" &&
nice -n 15 python3 -B tests/vision_norms/check.py "$out/norms"
```

The Python driver checks frozen SHA-256 digests of inputs, weights and
left-to-right FP32 references before each shape. Only guarded buffers go to
the child. Each row uses one 256-thread block. Threads take strided fused
square sums, then eight warp leaders supply partial sums in warp order.
Both paths use FP32 epsilon `1e-5` and multiply by the scale before the weight.

Expected outcomes for the checker are as follows.

- **Eight matches.** For 1×8, 3×200, 500×256 and 77×2048, each layout must
  give finite FP64 relative L2 error strictly below `1e-6` over the full case.
  In-place and separate FP32 output bytes must agree. Each buffer has 128
  guard bytes on each side. All guards, all BF16 weights and the separate
  source must survive unchanged. Separate output starts filled with NaNs.
- **Two rejections on 77×2048.** The separate `wrong-output` launch omits the
  last 256 columns only from the reduction. It must fail solely on finite
  relative error. The in-place `guard` launch flips only the low bit of the
  first trailing guard byte. Its payload must still match the clean run.

The checker must exit zero only with both expected rejections and all clean
matches. A child failure, malformed byte stream or unexpected fault fails the run.

# 1D Clamp-mode high-X reads

Standalone installed-consumer fixture (`surface_1d_clamp_x_high_read_installed`) for `surf1Dread` with `cudaBoundaryModeClamp` past the last element on a
non-layered `cudaSurfaceType1D` surface of six `uint32_t` words. `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2299, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge byte X = 20 and the out-of-range bytes X = 24, 28 and 2147483644. Pointer-out and value-return reads return the edge word.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeClamp` behaviour,
   then compares every emulator field with it.
3. **Controls:** The Zero substitution matches GB10 and is rejected by the Clamp expectation. A one-bit change in each compared result must fail the comparison. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_1d_clamp_x_high_read_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.

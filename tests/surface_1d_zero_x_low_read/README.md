# 1D Zero-Mode Negative-X Read Installed Replay

Standalone installed-consumer fixture (`surface_1d_zero_x_low_read_installed`) for `surf1Dread` with
`cudaBoundaryModeZero` below the first element of a non-layered `cudaSurfaceType1D` surface of six `uint32_t`
words. It compares the emulator bit for bit with the committed GB10 capture in `gb10_results.txt`
(gpuq gate job 2293, `nvcc -std=c++17 -arch=sm_121a capture.cu`, CUDA 13.5).

## What Is Verified

1. **Zero-mode reads below X = 0:** pointer-out `surf1Dread` and value-return `surf1Dread<uint32_t>` at
   byte X = -4, -8 and INT_MIN return exactly `00000000` from output registers pre-seeded with `deadbeef`.
   The legal read at X = 0 returns `a1d00000`.
2. **Backing array and guards:** all six seeded words `a1d00000` to `a1d00005` stay unchanged, and the
   16-byte prefix (`0x1D`) and suffix (`0xD1`) guards stay intact.
3. **Controls:**
   - `clamp_substitution`: `cudaBoundaryModeClamp` at the same coordinates returns `a1d00000` on GB10 and
     in the emulator, and the Zero expectation rejects it.
   - Mutation: flipping one bit in each of the eight Zero results must fail the GB10 comparison.
   - `corrupt_prefix_guard`: flips one bit in the last prefix byte, caught with exit code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_1d_zero_x_low_read_installed$' --output-on-failure
```

To recapture, compile `capture.cu` with the command above and run `capture baseline` and
`capture clamp_substitution` on a GB10 through `gpuq run --class gate`.

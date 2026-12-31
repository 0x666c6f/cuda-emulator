# FP4 and FP6 raw rounding codes

This relocated-header test runs the same source on the installed emulator,
CUDA 13.5.1 host, and GB10. It exercises scalar and two-lane conversions from
float, double, half, and BF16 to E2M1, E2M3, and E3M2.

`gb10.hex` has one 144-byte row per raw rounding code, in the order
`0, 1, 2, 3, 4, 7, 0x80000000, 0xffffffff`. It stores 16-bit little-endian
results from three signed input pairs per mode. CUDA 13.5.79 on GB10
(`nvcc -std=c++17 -arch=sm_121a`) produced four distinct recognized-mode rows.
Each unrecognized mode produced the round-to-nearest-even row. The CUDA 13.5.1
host output matched every byte. The raw-code test uses the toolchain's observed
fallback behavior for enum representations outside the enumerators.

Changing the installed fallback to round-toward-zero must change the raw-code
rows while preserving the four recognized-mode rows.

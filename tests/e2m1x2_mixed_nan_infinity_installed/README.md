# Packed E2M1 negative infinity beside quiet NaN

The installed packed-specials test covers positive quiet NaN first
and negative infinity second. This fixture adds the reverse order:
negative infinity (`0xff800000`) first and positive quiet NaN
(`0x7fc00000`) second.

CUDA 13.5.1 host and GB10 return `7f` in every rounding mode. Reducing
the NaN code in the relocated header changes the high nibble to give
`6f`. Independently dropping the infinity sign changes the low nibble
to give `77`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.

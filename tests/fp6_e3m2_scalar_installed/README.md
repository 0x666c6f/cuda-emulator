# Relocated Installed-Consumer Behavioral Replay for Scalar `__nv_fp6_e3m2`

`fp6_e3m2_scalar_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
scalar E3M2 golden (`tests/fp6_e3m2_scalar/gb10.json`):

- Word-for-word agreement on all 795,648 bytes (65,536 constructor rows x 12
  constructors + all 64 encoded E3M2 values x 18 output words, including
  representable extrema `+/-28.0` and signed zeros `+/-0.0`) and 33,554,432 FP32
  specials in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected rounding fault (`cudaRoundNearest` -> `cudaRoundZero`
  in `__nv_fp6_e3m2(float)`) and an injected signed-zero widening fault
  (`operator bool()` returning `__x != 0u` instead of `(__x & 0x1Fu) != 0u`).

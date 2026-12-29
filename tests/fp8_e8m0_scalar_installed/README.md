# Relocated Installed-Consumer Behavioral Replay for Scalar `__nv_fp8_e8m0`

`fp8_e8m0_scalar_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
scalar E8M0 golden (`tests/fp8_e8m0_scalar/gb10.json`):

- Bit-for-bit agreement on all 823,296 bytes (65,536 constructor rows x 12
  constructors + 256 encoded bytes x 18 output words) and 33,554,432 FP32
  specials in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected wrong-rounding constructor fault (`cudaRoundPosInf` ->
  `cudaRoundZero` in `__nv_fp8_e8m0(float)`) and an injected widening fault
  (`operator bool()` returning `__x != 0u` instead of `true`).

# Relocated Installed-Consumer Behavioral Replay for Scalar `__nv_fp8_e4m3`

`fp8_e4m3_scalar_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 358 scalar E4M3 golden (`tests/fp8_e4m3_scalar/gb10.json`):

- Word-for-word agreement on all 823,296 bytes (65,536 constructor rows x 12
  constructors + 256 encoded bytes x 18 output words) and 33,554,432 FP32
  specials in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected constructor saturation fault (`__NV_SATFINITE` ->
  `__NV_NOSAT` in `__nv_fp8_e4m3(float)`) and an injected signed-zero widening
  fault (`operator bool()` returning `__x != 0u` instead of `(__x & 0x7Fu) != 0u`).

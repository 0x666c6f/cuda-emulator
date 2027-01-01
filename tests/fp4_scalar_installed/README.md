# Relocated Installed-Consumer Behavioral Replay for Scalar `__nv_fp4_e2m1`

`fp4_scalar_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
scalar FP4 E2M1 golden (`tests/fp4_scalar/gb10.json`):

- Word-for-word agreement across all 788,736 bytes (65,536 constructor rows x
  12 constructors + all 16 canonical 4-bit encodings x 16 conversion operators)
  and all 33,554,432 FP32 special values in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected rounding fault (`cudaRoundNearest` -> `cudaRoundZero`
  in `__nv_fp4_e2m1(float)`) and a signed-zero `operator bool()` fault.

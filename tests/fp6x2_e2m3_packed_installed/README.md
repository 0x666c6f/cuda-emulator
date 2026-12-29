# Relocated Installed-Consumer Behavioral Replay for Packed `__nv_fp6x2_e2m3`

`fp6x2_e2m3_packed_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 443 packed FP6 E2M3x2 golden (`tests/fp6x2_e2m3_packed/gb10.json`):

- Word-for-word agreement across all 1,835,008 bytes (65,536 pair rows x 4
  constructors + all 65,536 packed 16-bit codes, including signed zeros
  `+/-0.0` and representable extrema `+/-7.5`) in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected saturation/extrema fault (`__NV_E2M3` -> `__NV_E3M2`),
  a rounding fault (`cudaRoundNearest` -> `cudaRoundZero`), and a constructor
  lane swap (`x.x <-> x.y`).

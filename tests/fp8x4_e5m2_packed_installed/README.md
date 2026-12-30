# Relocated Installed-Consumer Behavioral Replay for Packed `__nv_fp8x4_e5m2`

`fp8x4_e5m2_packed_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 528 packed E5M2x4 golden (`tests/fp8x4_e5m2_packed/gb10.json`):

- Word-for-word agreement across all 2,883,584 bytes (65,536 quad rows x 6
  constructors + 65,536 packed 32-bit widening encodings, including signed
  zeros, `±inf`, and all 6 NaN payloads) in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting an injected saturation fault (`__NV_SATFINITE` -> `__NV_NOSAT` in
  `__nv_fp8x4_e5m2(float4)`) and injected lane swaps in both constructor
  (`__nv_fp8x4_e5m2(float4)`) and widening (`operator float4() const`).

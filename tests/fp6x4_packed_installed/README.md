# Relocated Installed-Consumer Behavioral Replay for Packed FP6x4 (`__nv_fp6x4_e3m2` & `__nv_fp6x4_e2m3`)

`fp6x4_packed_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 655 packed FP6x4 golden (`tests/fp6x4_packed/gb10.json`):

- Byte-for-byte agreement across all 5,767,168 bytes (2 formats x (65,536 quad
  rows x 6 constructors + 65,536 packed 32-bit widening encodings)) in Debug
  and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting a constructor lane swap (`__nv_fp6x4_e3m2(float4)`), a rounding
  fault (`cudaRoundNearest` -> `cudaRoundZero` in `__nv_fp6x4_e2m3(float4)`),
  and a widening lane swap (`__nv_fp6x4_e2m3::operator float4() const`).

# Relocated Installed-Consumer Behavioral Replay for Packed `__nv_fp8x2_ue5m3`

`fp8x2_ue5m3_packed_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
packed UE5M3x2 golden (`tests/fp8x2_ue5m3_packed/gb10.json`):

- Word-for-word agreement across all 1,835,008 bytes (65,536 pair rows x 4
  constructors + all 65,536 packed 16-bit codes widened to `__half2`,
  `__nv_bfloat162`, and `float2`) in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting injected lane swaps in constructor (`__nv_fp8x2_ue5m3(__half2)`),
  `operator float2() const`, and `operator __half2() const`.

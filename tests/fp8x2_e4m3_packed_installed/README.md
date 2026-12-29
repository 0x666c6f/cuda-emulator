# Relocated Installed-Consumer Behavioral Replay for Packed `__nv_fp8x2_e4m3`

`fp8x2_e4m3_packed_installed` installs `cuda-emulator` into a disposable
prefix, relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 488 packed E4M3x2 golden (`tests/fp8x2_e4m3_packed/gb10.json`):

- Word-for-word agreement across all 1,835,008 bytes (65,536 pair rows x 4
  constructors + all 65,536 packed 16-bit widening codes) in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting injected lane swaps in both constructor (`__nv_fp8x2_e4m3(__half2)`)
  and widening (`operator float2() const`).

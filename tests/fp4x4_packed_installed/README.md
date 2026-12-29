# Relocated Installed-Consumer Behavioral Replay for Packed `__nv_fp4x4_e2m1`

`fp4x4_packed_installed` installs `cuda-emulator` into a disposable prefix,
relocates it to a fresh directory, builds a standalone consumer via
`find_package(cuda_emulator CONFIG REQUIRED)`, and replays the retained GB10
job 432 packed FP4 E2M1x4 golden (`tests/fp4x4_packed/gb10.json`):

- Byte-for-byte agreement across all 2,097,152 bytes (65,536 quad rows x 6
  constructors + 65,536 packed 16-bit widening encodings) in Debug and Release.
- End-to-end negative controls on the disposable relocated installation
  rejecting injected lane-order swaps in both constructor
  (`__nv_fp4x4_e2m1(float4)`) and widening (`operator float4() const`).

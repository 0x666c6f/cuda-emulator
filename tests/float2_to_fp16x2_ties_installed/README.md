# Relocated Installed float2 to FP16x2 Halfway-Ties Check

Verifies `float2` to packed FP16x2 (`__float22half2_rn` and `__floats2half2_rn`)
round-to-nearest-even across 16 asymmetric pairs of opposite-parity halfway ties
at the normal-to-subnormal boundary, subnormal ties, normal/carry-out ties,
overflow-to-infinity ties, and signed zeros from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping the BF16 fixture separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, and low/high
16-bit lane words against `golden.json`, which records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) host `cuda_fp16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `half.h` (flushing
subnormal FP16 lanes to signed zero in `__floats2half2_rn`, and swapping
low/high lanes) and verify both faults are detected.

GB10 parity: `gb10.cu` runs the same cases in a kernel, with inputs loaded at run time, and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `75b6cd83c44a8c14ccce21304c8cddd3aa8dc82b801cb136e91af54607b7cb40`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.

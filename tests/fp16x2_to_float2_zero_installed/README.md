# Relocated Installed FP16x2 to float2 Conversion Check (Signed-Zero and Subnormal Pairs)

Verifies packed FP16x2 (`__half2`) to `float2` widening (`__half22float2`,
`__low2float`, and `__high2float`) across 16 asymmetric signed-zero, subnormal,
normal-boundary, max-finite, and infinity pairs from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping classification and arithmetic requests
separate).

`check.cpp` compares exact 32-bit IEEE 754 `float` output words against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_fp16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `half.h` (swapping low and
high lanes in `__half22float2`, and dropping the `-0.0` sign bit on the low lane)
and verify both faults are detected.

GB10 parity: `gb10.cu` runs the same cases in one kernel and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `a1fc94873d70dfee267f0e59d51a082bbca062f542fcbd826a3e1040205d2471`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.

# Relocated Installed float2 to BF16x2 Halfway-Ties Check

Verifies `float2` to packed BF16x2 (`__float22bfloat162_rn` and
`__floats2bfloat162_rn`) round-to-nearest-even across 16 asymmetric pairs of
opposite-parity halfway ties (normal, carry-out, subnormal, subnormal-to-normal,
overflow-to-infinity, neighbors, and signed zeros) from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping widening submissions separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, and low/high
16-bit lane words against `golden.json`, which records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `include/cuda_bf16.h`
(replacing `__float2bfloat16_rn` with truncation `__float2bfloat16_rz`, and
swapping low/high lanes in `__floats2bfloat162_rn`) and verify both faults are
detected.

# Relocated Installed float2 to BF16x2 Signed-Underflow Check

Verifies `float2` to packed BF16x2 (`__float22bfloat162_rn` and
`__floats2bfloat162_rn`) across 12 asymmetric underflow pairs distinguishing
signed zero (`0x0000`/`0x8000`) from least signed subnormal (`0x0001`/`0x8001`),
including `+/-FLT_TRUE_MIN` and `0x00008000`/`0x00008001` neighbors, from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation, in both
default and `CUDA_EMU_ENABLE_VECTORS` builds (keeping overflow and halfway
fixtures separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, and low/high
16-bit lane words against `golden.json`, which records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `include/cuda_bf16.h`
(dropping the `-0.0` sign bit to `+0.0`, and swapping low/high lanes in
`__floats2bfloat162_rn`) and verify both faults are detected.

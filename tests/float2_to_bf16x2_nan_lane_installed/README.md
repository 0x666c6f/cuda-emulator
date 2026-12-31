# Relocated Installed float2 to BF16x2 NaN-Lane Check

Verifies `float2` to packed BF16x2 (`__float22bfloat162_rn` and
`__floats2bfloat162_rn`) across 12 asymmetric pairs combining quiet/signaling
NaNs (`0x7FC00000`, `0xFFC00001`, `0x7F800001`, `0xFF800001`, `0xFFFFFFFF`) with
finite, signed-zero, and infinity lanes from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping the signed-underflow submission
separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, canonical
`0x7FFF` NaN and finite lane words, and `__hisnan`/`__hisnan2` class predicates
against `golden.json`, which records a CPU-first toolkit host reference captured
from local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `include/cuda_bf16.h`
(replacing NaN lanes with `+Inf` `0x7F80` as a wrong-class fault, and swapping
low/high lanes in `__floats2bfloat162_rn`) and verify both faults are detected.

GB10 parity: `gb10.cu` runs the same cases in one kernel and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `d878dff08aff836ffced99020400878a17e4f4cec818e4d7f65900e9c4d50e66`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.

# MXFP4 decode probes

From the repository root with GNU C++17 and Python 3.10+ on little-endian Linux, run

```sh
python3 -IB tests/p1_mxf4_decode/check.py SPARKPLUG_GIT_REPOSITORY
```

This manual CPU fixture binds the four counted MXFP4 cases in Sparkplug
`daa208b9`, `prototypes/bench/bench.cu` lines 460, 461, 463 and 464.
It reads verified Git blobs into a temporary directory. It uses both decode
kernels in `probe.cuh`, the exact digit staging section of `p1_experts.cu`
(lines 65 to 105) and the benchmark mixer (lines 79 to 84). The driver
recreates the finite input masks, launches and transfers locally.

The independent scalar check uses signed half units for A and signed
multiples of 2^-24 for FP16. It rounds grid indices to nearest even and
extracts low digits by division with remainder. The stored predictions
freeze SHA-256 values for codes, scales and FP32 output for A, and FP16
input, packed digits, scales and FP32 output for B. Every plane has
128 guard bytes on each side. The check compares all bytes, including
positive zero from the identity products. W1 and W2 have the same flat
data. The launch record distinguishes their 256 and 48 blocks.

Faults exchange the last two A scale words or replace the final low digit
of B before a second decode. The complete wrong result must match the
prediction and differ from clean. D2 and W3 are refused by this harness.
Only mode 0 of the CPU MXFP4 instruction is used. This excludes the
informational extreme-scale case, other formats, expert kernels,
benchmark timing and the device runtime. It provides no hardware
parity or production coverage.

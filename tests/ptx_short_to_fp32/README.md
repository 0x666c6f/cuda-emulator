# Scalar FP16 and BF16 widening to FP32

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt[.ftz][.sat].f32.f16` | Widen FP16 exactly, canonicalize NaNs, and apply optional unit saturation | Four exhaustive digests |
| `cvt[.ftz].f32.bf16` | Widen raw BF16 bits. FTZ also flushes FP32 subnormals and canonicalizes NaNs. | Two exhaustive digests |

GB10 gate 1609, CUDA 13.5.1, sm_121a. Each form tests all 65,536 source
encodings. Native optimizer settings agree. Removing FP16 saturation
changes 50,175 rows. Removing BF16 FTZ changes 254 signed subnormal inputs
and 254 NaN inputs. Both signs of zero are tested. The tested BF16
saturation and integer-rounding spellings fail in NVCC and strict lowering.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

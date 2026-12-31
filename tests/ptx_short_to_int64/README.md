# FP16 and BF16 to 64-bit integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s64,u64}.f16` | Widen exactly to FP32, round to integer and clamp to the destination range | Eight exhaustive digests |
| `cvt.{rni,rzi,rmi,rpi}.{s64,u64}.bf16` | Widen exactly to FP32, round to integer and clamp to the destination range | Eight exhaustive digests |

GB10 gate 1610, CUDA 13.5.1, sm_121a. Each form tests all 65,536 source
encodings, including subnormals, infinities, and every NaN payload and sign.
The NaN result is `8000000000000000` for either destination type. Native
optimizer settings agree. Replacing the signed BF16 NaN result with zero
changes 254 rows. The FP16 and BF16 rounding mutations change 11,264 and
17,024 rows respectively. Each mutation changes one column. The tested
BF16 FTZ and explicit saturation spellings fail in NVCC and strict lowering.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion and NaN results](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

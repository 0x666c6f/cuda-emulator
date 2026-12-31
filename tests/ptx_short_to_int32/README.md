# FP16 and BF16 to 32-bit integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s32,u32}.f16` | Decode FP16 exactly, round and clamp to the destination range | Eight exhaustive digests |
| `cvt.{rni,rzi,rmi,rpi}.{s32,u32}.bf16` | Decode BF16 exactly, round and clamp to the destination range | Eight exhaustive digests |

GB10 gate 1740, CUDA 13.5.1, sm_121a. Each form tests all 65,536 source
encodings, including subnormals, infinities, and every NaN payload and sign.
NaNs become zero. Native optimization levels agree. Substituting infinity
for BF16 NaNs changes 254 signed results. The FP16 and BF16 rounding
mutations change 11,264 and 17,024 rows, respectively. All three mutations
affect only their intended column. NVCC and strict lowering reject the
tested BF16 FTZ and explicit saturation spellings.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion and NaN results](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

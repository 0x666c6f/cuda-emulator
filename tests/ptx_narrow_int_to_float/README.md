# Byte and 16-bit integers to FP32 and FP64

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.rn.{f32,f64}.{s8,u8,s16,u16}` | Read the low bits corresponding to the source type, interpret the signedness and widen exactly | Eight exhaustive register-word digests |
| `cvt.rn.sat.{f32,f64}.{s8,u8,s16,u16}` | Decode the source integer, clamp to [0,1] and encode exactly | Eight exhaustive register-word digests |

GB10 gate 1739, CUDA 13.5.1, sm_121a. Every form tests all 65,536 input
register words, including every upper-byte pattern for the byte forms.
Native optimization levels agree. Removing saturation from signed byte
conversion changes 65,024 rows. Reinterpreting an unsigned short as
signed changes 32,768 rows. Each mutation changes one column. NVCC and
strict lowering reject the tested integer-rounding and FP64 FTZ spellings.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion and operand size](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

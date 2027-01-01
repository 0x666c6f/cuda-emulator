# Wide integers to BF16

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rn,rz,rm,rp}.bf16.{s32,u32}` | Round the exact signed or unsigned 32-bit integer directly to BF16 | Eight sampled column digests |
| `cvt.{rn,rz,rm,rp}.bf16.{s64,u64}` | Round the exact signed or unsigned 64-bit integer directly to BF16 | Eight sampled column digests |

GB10 gate 1476, CUDA 13.5.1, sm_121a. The 65,536 rows per form cover
integer values around BF16 midpoints and deterministic full-width samples.
Native optimizer levels agree for all rows. Reinterpreting an unsigned
64-bit input as signed changes 32,766 rows. Replacing signed 32-bit round
up with round toward zero changes 30,530 rows. Unsupported saturation and
FTZ spellings are rejected by NVCC and strict lowering.

Reproduce with `nvcc -std=c++17 -arch=sm_121a convert.cu -o convert` and
run from `normal-out` on a GB10 via gpuq. Repeat with `-Xptxas=-O0` and
`-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays the frozen digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

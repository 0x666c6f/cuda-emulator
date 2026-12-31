# Scalar 16-bit integers to FP16 and BF16

Each row uses one of the 65,536 possible source register words.

| PTX form | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rn,rz,rm,rp}.f16.{s16,u16}` | Round the exact signed or unsigned integer to FP16 | Eight exhaustive column digests in `gb10.json` |
| `cvt.{rn,rz,rm,rp}.sat.f16.{s16,u16}` | Clip to [0,1] and encode the exact result as FP16 | Eight exhaustive column digests in `gb10.json` |
| `cvt.{rn,rz,rm,rp}.bf16.{s16,u16}` | Round the exact signed or unsigned integer to BF16 | Eight exhaustive column digests in `gb10.json` |

The inputs include all integer midpoints and each value around FP16
overflow. This slice validates the `h` / `h` operand constraints.

CUDA 13.5.1, NVCC 13.5.79, `sm_121a`, GB10 gate 1439. The two native
assembler optimization levels agree on all 1,572,864 words per panel.
Removing the signed FP16 saturation changes 65,534 rows. Changing
unsigned BF16 rounding from up to toward-zero changes 64,256 rows. Each
mutation changes one column. The tested BF16 `.sat` and `.ftz` forms are
rejected by NVCC and strict lowering.

CTest replays the normal and mutated panels. To reproduce the native panel,
build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through the GB10 queue from an empty output directory. Repeat with
`-Xptxas=-O0` and with `-DMUTANT` for directories `low-out` and
`mutant-out`, using `normal-out` for the default build. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digest record. See [PTX ISA, cvt][cvt].

[cvt]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt

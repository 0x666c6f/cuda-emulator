# Wide integers to FP16

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rn,rz,rm,rp}.f16.{s32,u32}` | Round directly to FP16, including mode-dependent overflow | Eight sampled column digests |
| `cvt.{rn,rz,rm,rp}.f16.{s64,u64}` | Round directly to FP16, including mode-dependent overflow | Eight sampled column digests |

GB10 gate 1537, CUDA 13.5.1, sm_121a. The 65,536 sampled inputs per form
include the neighboring integer values at 65,504 (largest finite FP16)
and 65,520 (nearest-even overflow threshold), and the signed and unsigned
source extremes. Native optimization levels agree. Changing unsigned
nearest-even to toward-zero changes 39,188 rows. Changing signed round
down to round up changes 61,976 rows. Each mutation changes one column.
NVCC and strict lowering reject the tested FTZ and finite saturation forms.

Build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through gpuq from `normal-out`. Repeat with `-Xptxas=-O0` and `-DMUTANT`
from `low-out` and `mutant-out`. Run `python3 -B freeze.py <capture-directory>`
to check the independent oracle and emit the digests. CTest replays those
digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

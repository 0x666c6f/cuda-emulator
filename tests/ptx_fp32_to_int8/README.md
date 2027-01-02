# FP32 to byte integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s8,u8}.f32` | Round and clip to the destination byte range, then sign-extend or zero-extend to the 16-bit register | Eight sampled column digests |
| `cvt.{rni,rzi,rmi,rpi}.ftz.{s8,u8}.f32` | Flush FP32 input subnormals before rounding, clipping, and extending | Eight sampled column digests |

GB10 gate 1567, CUDA 13.5.1, sm_121a. Each form checks 65,536 sampled inputs
including signed zeros, subnormals, integer boundaries, infinities, and
both NaN signs and sampled payloads. Native optimizer settings agree.
Changing signed nearest-even rounding to toward-zero changes 2,334 rows.
Removing FTZ from unsigned round-up changes 10,265 rows. NVCC and strict
lowering reject the tested floating rounding and finite saturation
modifiers.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

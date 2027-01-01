# FP16 to byte integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.s8.f16` | Round, clip to [-128,127] and sign-extend to the 16-bit destination register | Four exhaustive digests |
| `cvt.{rni,rzi,rmi,rpi}.u8.f16` | Round, clip to [0,255] and zero-extend to the 16-bit destination register | Four exhaustive digests |

GB10 gate 1474, CUDA 13.5.1, sm_121a. Each form checks all 65,536 FP16
encodings, including subnormals, infinities and both NaN signs and payloads.
NaNs become zero. Normal and low-optimization native captures agree.
Changing signed nearest-even rounding to toward-zero changes 9,080 rows.
Changing unsigned rounding from down to up changes 23,289 rows. Unsupported
rounding and FTZ spellings are rejected by NVCC and strict lowering.

Reproduce with `nvcc -std=c++17 -arch=sm_121a convert.cu -o convert` and
run from `normal-out` on a GB10 via gpuq. Repeat with `-Xptxas=-O0` and
`-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays the frozen digests.

[PTX ISA conversion and register extension](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

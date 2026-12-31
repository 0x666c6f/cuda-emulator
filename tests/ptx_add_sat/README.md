# add.sat from libcu++, held to a GB10

libcu++ 3.5.0 (CUDA 13.5) writes `cuda::std::saturating_add` for device code as
inline PTX: `add.sat.s32`, `add.sat.u32`, `add.sat.s8x4`, `add.sat.u8x4`,
`add.sat.s16x2` and `add.sat.u16x2` (`cuda/std/__numeric/saturating_add.h`).
`tools/inline_ptx.py` lowers each to `emu::ptx::add_sat`, which sums every lane
exactly and clamps it to the lane's signed or unsigned range. These are the
only `add.sat` forms that ptxas accepts for `sm_121a`; the check also requires
`add.sat.s16`, `add.sat.u64` and `add.sat.ftz.s32` to stay refused.

`capture.cu` is the unchanged CUDA source that produced `gb10.out` on GB10
(gpuq gate job 2249, `nvcc -O3 -std=c++17 -arch=sm_121a`, identical bytes on
two runs). The assembler matters: use CUDA 13.5 (`/usr/local/cuda-13.5/bin/nvcc`,
V13.5.79) with `-gencode arch=compute_121a,code=sm_121a`. `add.sat` beyond `.s32` needs
PTX `.version 9.2` or later and the `sm_121a` target. CUDA 13.0 (PTX 9.0) refuses it, and so
does the generic `compute_121` PTX that `-arch=sm_121a -c` also embeds. `inputs.bin` comes from `inputs.py`: every pair of 64 edge words at
the limits of 8, 16 and 32 bits, 4,096 pairs. Its 24,576 result words equal
the exact clamped sum, which `check.py` recomputes as a second oracle.

`replay.cu` holds the same six `asm` statements with the same operand casts.
`check.py` translates it, builds it against the emulator and requires all
24,576 words to match `gb10.out`. With `-DMUTANT` the s32 and s8x4 statements
run with the wrong signedness, which must change exactly 1,608 and 2,012 rows.

`replay.cu` also runs `cuda::add_overflow`'s `add.cc.u32` with `addc.u32 %1, 0, 0;`,
whose immediate operands the carry chain now accepts. Its sum and carry-out are
held to the exact 33-bit sum of every pair (CPU oracle; not part of the capture).

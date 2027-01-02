# Unsigned scalar saturating add

The instruction `add.sat.u32` clamps a sum larger than UINT32_MAX.
The wrapping `add.u32` control uses the same inputs. The frozen GB10
corpus has all pairings of nine boundary values and a deterministic
sweep. Replacing the saturating add with wrapping changes only its
column. Strict lowering and NVCC reject the tested unsigned saturating
subtraction and the wrong register width.

The capture needs CUDA 13.5 (`/usr/local/cuda-13.5/bin/nvcc`) with
`-gencode arch=compute_121a,code=sm_121a`: `add.sat.u32` needs PTX `.version 9.2`
or later and the `sm_121a` target. CUDA 13.0, and the generic `compute_121` PTX that
`-arch=sm_121a -c` also embeds, refuse it. On GB10 it assembles to `VIADD.32.ISAT`.

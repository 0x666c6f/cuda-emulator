# Unsigned scalar saturating add

The instruction `add.sat.u32` clamps a sum larger than UINT32_MAX.
The wrapping `add.u32` control uses the same inputs. The frozen GB10
corpus has all pairings of nine boundary values and a deterministic
sweep. Replacing the saturating add with wrapping changes only its
column. Strict lowering and NVCC reject the tested unsigned saturating
subtraction and the wrong register width.

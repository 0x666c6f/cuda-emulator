# RTX 4060 Ti (`sm_89`) scalar and conversion parity

`sm89_math.txt` records real NVIDIA GeForce RTX 4060 Ti (`sm_89`, CUDA 13.5) outputs for:

- `640` FP32 pairs (`24 x 24` boundary grid including zeros, subnormals, `2^-10` tie, `448`/`480`, `FLT_MAX`, infinities, quiet/signaling NaNs, plus `64` random pairs):
  - `__fdiv_rn`: `0` diffs
  - `__fsub_rn`: `0` diffs
  - `cvt.rn.satfinite.e4m3x2.f32`: `0` diffs (NaNs map to `0x7F` on `sm_89`; `tests/e4m3_pack/` continues to abort on NaN because PTX leaves `0x7F` vs `0xFF` open)
- `121` FP64 pairs (`11 x 11` boundary grid):
  - `__ddiv_rn`: `0` numeric diffs (records only quiet-NaN payload differences between local `0x7fffffffffffffff` and device NaN bits)
  - `__dsub_rn`: `0` diffs on all non-NaN, non-same-sign-infinity pairs (excluded cases intentionally abort in `__dsub_rn`)

`ctest` runs `check.cpp` (`sm89_parity`) and `check_extra.cpp` (`sm89_core_extra`) on CPU with no GPU required.

`sm89_core_extra.txt` additionally records `640` FP32 triples, `64` FP64 pairs, and `256` FP8 byte pairs covering `__fmul_rn`, `__fadd_rn`, `__fmaf_rn`, `__float2int_rn`, `__float2half_rn`, `__half2float`, `__dadd_rn`, `__dmul_rn`, `emu::clz`, `__popc`, `__byte_perm`, `emu::tensor_inputs::e4m3x2_to_f16x2`, and `emu::tensor_inputs::e4m3x2_to_bf16x2` (the file also records E5M2 columns ignored here because E5M2 helpers live outside `emu/` on this branch).

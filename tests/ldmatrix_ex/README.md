# Extended `ldmatrix` variants

Include `ldmatrix_ex.h` explicitly (outside API 1; ABI 2 unchanged) for:

- `emu::ldmatrix_ex::x1`, `emu::ldmatrix_ex::x2` (`m8n8.{x1,x2}.shared.b16`)
- `emu::ldmatrix_ex::x1_trans`, `emu::ldmatrix_ex::x2_trans`, `emu::ldmatrix_ex::x4_trans` (`m8n8.{x1,x2,x4}.trans.shared.b16`)

`sm89.txt` records all 32 lanes from an NVIDIA GeForce RTX 4060 Ti (`sm_89`, CUDA 13.5).

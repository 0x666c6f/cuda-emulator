# PTX ISA 9.5 Extended-Precision Integer Carry-Chain (`sm_121a`)

Bit-exact GB10 vs CPU emulator replay for all **56** `sm_121a`-accepted executable forms in PTX ISA 9.5 Section 9.7.2:

- `add.cc.{u32,s32,u64,s64}`, `addc.{u16,s16,u32,s32,u64,s64}`, `addc.cc.{u32,s32,u64,s64}`
- `sub.cc.{u32,s32,u64,s64}`, `subc.{u16,s16,u32,s32,u64,s64}`, `subc.cc.{u32,s32,u64,s64}`
- `mad.{lo,hi}.cc.{u32,s32,u64,s64}`, `madc.{lo,hi}.{u16,s16,u32,s32,u64,s64}`, `madc.{lo,hi}.cc.{u32,s32,u64,s64}`

All 16 `.cc.{u16,s16}` forms rejected by `ptxas --gpu-name sm_121a` and any carry-flag consumer without a prior `.cc` producer in the same `asm` block fail closed at translation.

## Empirical GB10 `sm_121a` Hardware Findings (`gpuq` gate 945)

1. **True carry-out subtraction polarity (`CC.CF`):** On GB10 `sm_121a`, `sub.cc` computes `a + (~b) + 1` with `CC.CF = (a >= b)` (inverted borrow), and `subc` computes `a + (~b) + CC.CF = a - b - (1 - CC.CF)`. Verified across 512/512 mixed `add.cc -> subc` and `sub.cc -> addc` cases.
2. **`madc.hi.{u16,s16}` 32-bit widening:** On GB10 `sm_121a` (`ptxas` 13.5), `madc.hi.{u16,s16}` lowers through 32-bit `IMAD.HI.X`, taking bits `[47:32]` (`>> 32`) of the 32-bit widened product (`0` for `u16`, sign-extension `0xFFFF`/`0` for `s16`) rather than bits `[31:16]`. Verified across 512/512 cases.

## Reproducing the GB10 digest

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 945, two consecutive identical runs, 184,320 bytes, SHA-256 `c4307787557a87f4e0ce9afe32a42fd5a84a985827c2896348cbe584d0c7cea7`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay out.bin
sha256sum out.bin
```

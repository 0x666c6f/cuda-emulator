# PTX ISA 9.5 Integer-to-Integer Conversions (`sm_121a`)

Bit-exact GB10 vs CPU emulator replay for all **102** `ptxas sm_121a`-accepted executable forms in PTX ISA 9.5 Section 9.7.9 across `{u8,s8,u16,s16,u32,s32,u64,s64}`:

- All **64** non-saturating `cvt.<dst>.<src>` forms (sign-extension, zero-extension, and truncation across 8/16/32/64-bit signed and unsigned integers)
- All **38** saturating `cvt.sat.<dst>.<src>` forms where `[min_src, max_src]` is not a subset of `[min_dst, max_dst]`
- All **26** redundant `cvt.sat.<dst>.<src>` forms rejected by `ptxas --gpu-name sm_121a` fail closed at translation

## Reproducing the GB10 digest

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 993, two consecutive identical runs, 225,280 bytes, SHA-256 `521386a28ee2ec5b8d8ac7d3e7542b6291833d8c623d257c2de13ebf9ba34b9c`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay out.bin
sha256sum out.bin
```

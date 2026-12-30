# PTX ISA 9.5 Scalar `mov` & Vector Pack/Unpack (`sm_121a`)

Bit-exact GB10 vs CPU emulator replay for all **26** `ptxas sm_121a`-accepted executable forms in PTX ISA 9.5 Section 9.7.8:

- All **12** scalar register-to-register `mov` forms (`pred`, `b16`, `b32`, `b64`, `u16`, `s16`, `u32`, `s32`, `u64`, `s64`, `f32`, `f64`) plus **4** bit-reinterpreting forms (`mov.b32 f<->r`, `mov.b64 d<->l`, preserving signaling NaN payloads bit-for-bit)
- All **10** vector pack/unpack forms (`mov.b16 {b,b}<->h`, `mov.b32 {h,h}<->r/f`, `mov.b64 {r,r}<->l/d`, `mov.b64 {f,f}<->l`, `mov.b64 {h,h,h,h}<->l`)

## Reproducing the GB10 digest

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 1012, two consecutive identical runs, 106,496 bytes, SHA-256 `9a94ebf3c56427594b9dab146ea4033f288ec4e623490900ee207a049ba019db`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay out.bin
sha256sum out.bin
```

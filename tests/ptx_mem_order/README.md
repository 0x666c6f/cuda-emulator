# PTX ISA 9.5 Memory-Ordered Loads & Stores (`sm_121a`)

Bit-exact GB10 vs CPU emulator replay for all **396** `ptxas sm_121a`-accepted executable forms in PTX ISA 9.5 Section 9.7.8:

- **198** loads: `ld.{relaxed,acquire}.{cta,gpu,sys}.{global,shared,shared::cta}.{b16,u16,s16,b32,u32,s32,f32,b64,u64,s64,f64}`
- **198** stores: `st.{relaxed,release}.{cta,gpu,sys}.{global,shared,shared::cta}.{b16,u16,s16,b32,u32,s32,f32,b64,u64,s64,f64}`
- **198** invalid orderings (`ld.release.*`, `st.acquire.*`) rejected fail-closed at translation; null global pointers, shared-in-global accesses, and misaligned accesses trap fail-closed at runtime.

## Reproducing the GB10 digest

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 1045, two consecutive identical runs, 2,048 bytes across 256 threads, SHA-256 `34360953335f06b8500936e1852becf96e891961422ee5d71b9850c3a3673cdd`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay out.bin
sha256sum out.bin
```

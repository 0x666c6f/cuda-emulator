# PTX ISA 9.5 Special Registers (`sm_121a`)

GB10 vs CPU emulator replay for **59** newly added `sm_121a` PTX ISA 9.5 Section 10 special registers (including all 7 unowned `<cuda/ptx>` special registers, raising `<cuda/ptx>` `sm_121a` translated statements from `661 -> 668 / 1,170` while preserving all 3 Lane-5 `EMU-PTX-SHARED-SIZES-01` refusals `%nsmid`, `%total_smem_size`, `%aggr_smem_size`):

- **Deterministic bit-exact (21 registers, `det.bin`):** `%tid.w`, `%ntid.w`, `%ctaid.w`, `%nctaid.w` (all `0` on GB10 `sm_121a`), `%current_graph_exec` (`0ULL` outside device-side graph launch), `%pm0..%pm7`, `%pm0_64..%pm7_64` (`0`).
- **Driver-defined / nondeterministic semantic invariants (38 registers, `inv.txt`):** `%warpid` (`< nwarpid`, warp-uniform), `%smid` (`< 48`, CTA-uniform), `%gridid` (`> 0`, grid-uniform, strictly increasing across launches), `%globaltimer` / `_lo` / `_hi` (`> 0`, monotonic, coherent lo/hi decomposition), and `%envreg0..%envreg31` (driver-initialized, grid-uniform across all threads of one launch).

## Reproducing the GB10 capture

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 970, two consecutive identical runs, 30,720 bytes, SHA-256 `4c7eea521d2218c5965fd3666c694a967a939e29a6928d528b6ed1101176b8ac`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay det.bin inv.txt
sha256sum det.bin && cat inv.txt
```

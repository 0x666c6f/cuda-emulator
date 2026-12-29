# CUDA 13.5 `cuda::pcg64` Large 64-bit `discard` and Split-Jump Replay

Standalone GB10 bit-exact replay (`gpuq` job 755, `nvcc 13.5 -arch=sm_121a`) covering high-bit 64-bit `cuda::pcg64::discard(unsigned long long)` exponents (bits 20..63 up to `UINT64_MAX`) and split-jump additivity (`discard(a); discard(b) == discard(a + b)`), extending `tests/libcudacxx_pcg/`.

- **112 retained 64-bit words:** 4 fixed seeds (`default_seed`, `0`, `0x0123456789abcdef`, `UINT64_MAX`) x 6 large jumps (`1<<20`, `1<<32`, `(1<<40)+777`, `(1<<52)+0x12345`, `(1<<63)-1`, `UINT64_MAX`) x 4 draws (`large_discard`, 96 words) + 4 split-jump additivity checks (`split_jump`, 16 words), verified across 4 `CUDA_EMU_WARP_ORDER` schedules in clean relocated Debug and Release `find_package(cuda_emulator)` installs.
- **Wrong-state control:** `-DCUDA_EMU_PCG_DISCARD_FAULT_WRONG_STATE` perturbs one high-bit jump and one split-jump state (7/112 mismatches across both groups) and is rejected in all 4 schedules in both Debug and Release.
- **Pinned flag:** `-DCCCL_DISABLE_FP16_SUPPORT` (matching `tests/libcudacxx_pcg/`). Zero core header changes (zero declaration census delta).

# CUDA 13.5 `cuda::pcg64` `constexpr`/Runtime Parity & Copy-State Replay

Standalone GB10 bit-exact replay (`gpuq` job 775, `nvcc 13.5 -arch=sm_121a`) covering `constexpr` compile-time vs. runtime parity, copy construction / copy assignment 128-bit state independence, and `min()` / `max()` / `default_seed` bounds on `cuda::pcg64`.

- **64 retained 64-bit words:** 32 `constexpr`-vs-runtime words (`constexpr_seq`) + 32 copy-ctor/copy-assign/bounds words (`copy_assign_bounds`), verified across 4 `CUDA_EMU_WARP_ORDER` schedules in clean relocated Debug and Release `find_package(cuda_emulator)` installs.
- **Wrong-result control:** `-DCUDA_EMU_PCG_COPY_FAULT_WRONG_STATE` perturbs the copied engine state before equivalence and draw checks (12/64 mismatches strictly in `copy_assign_bounds`) and is rejected across all 4 schedules in both Debug and Release.
- **Pinned flag:** `-DCCCL_DISABLE_FP16_SUPPORT` (matching `tests/libcudacxx_pcg/`). Zero core header changes (zero declaration census delta).

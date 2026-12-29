# CUDA 13.5 `<cuda/bit>` GB10 Replay & Relocated Installed Consumer

Verifies CUDA 13.5 `<cuda/bit>` (`cuda::bit_reverse`, `cuda::bitfield_extract`, `cuda::bitfield_insert`, `cuda::bitmask`) across `uint8_t`, `uint16_t`, `uint32_t`, and `uint64_t` against GB10 (`sm_121a`, `gpuq` job 833):

- **17 exact `noexcept` signatures** asserted at compile time (`cases.h`), with 3 wrong-signature controls (`CUDA_EMU_BIT_FAULT_WRONG_SIG_NOEXCEPT`, `CUDA_EMU_BIT_FAULT_WRONG_SIG_RET`, `CUDA_EMU_BIT_FAULT_WRONG_SIG_SIGNED`) rejected.
- **64 fixed boundary values** (`golden.txt`, `TOTAL` `sha256=cb69ef40a3128f3b...`) covering zero-width, full-width, top-bit, `start == digits` zero-width, and extraneous-source-bit cases replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`).
- **Wrong-value control** (`CUDA_EMU_BIT_FAULT_WRONG_VALUE`) caught strictly in `bitfield_insert` across all 4 schedules.
- **Relocated installed consumer** (`libcudacxx_bit_installed`) verifies `tools/check_core.py --package`, zero source-tree links (`ldd` and `-H`), exact replay, wrong-value control, and all 3 wrong-signature controls in both Debug and Release.

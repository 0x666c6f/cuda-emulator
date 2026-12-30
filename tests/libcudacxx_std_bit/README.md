# CUDA 13.5 `<cuda/std/bit>` Integer Bit Operations Relocated Fixture

Verifies CUDA 13.5 `<cuda/std/bit>` integer bit-operation signatures and 32 zero/width-boundary runtime cases (`count_and_popcount`, `power_of_two_and_width`, `rotate`, `byteswap_and_endian`) from relocated Debug and Release installations:

- **Compile signatures (`cases.h`):** `countl_zero`/`one`, `countr_zero`/`one`, `popcount`, `has_single_bit`, `bit_width`, `bit_floor`, `bit_ceil`, `rotl`, `rotr`, `byteswap`, and `endian` (`noexcept`); 3 wrong-signature controls (`SIGNED_POPCOUNT`, `WRONG_RET_BIT_WIDTH`, `NON_NOEXCEPT_ROTL`) rejected.
- **32 runtime cases (`golden.txt`, `TOTAL` `sha256=c047118809623ded...`):** replayed across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`), with wrong-operation control (`CUDA_EMU_STD_BIT_FAULT_WRONG_OP`) caught strictly in `rotate`.
- **Relocated package isolation (`libcudacxx_std_bit_installed`):** verifies `tools/check_core.py --package` and zero source-tree links (`CMakeCache.txt`, `ldd`, `-H`) in Debug and Release.

# `libcudacxx_bit_cast_constexpr_array`

Standalone test-only CTest fixture verifying CUDA 13.5 C++20 `consteval` `cuda::std::bit_cast` on trivially copyable fixed arrays (`cuda::std::array` and fixed-array-bearing structs `FixedF32x2`/`FixedF64x2`) with representative signed-zero words (`+0.0f`/`-0.0f`, `+0.0`/`-0.0`) and special-value payloads in both build-tree and relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Coverage & Controls
- **32 `consteval` cases** across 4 groups (`constexpr_f32_signed_zero_arrays`, `constexpr_f64_signed_zero_arrays`, `constexpr_signed_zero_and_specials_arrays`, `constexpr_fixed_array_aggregates_and_chains`), materialized into `CONSTEXPR_TABLE[32]` and validated as non-type template parameters (`ConstTag<V>`).
- **4 CTest targets** under `CUDA_EMULATOR_LIBCUDACXX`:
  - `libcudacxx_bit_cast_constexpr_array_replay`: 32/32 exact across 4 warp schedules (`TOTAL=8633fa0e64616beb3b8d8936f71858a12acdb90a2125f729aae34709126b9845`).
  - `libcudacxx_bit_cast_constexpr_array_sign_flip`: planted `-0.0f -> +0.0f` control caught strictly in `constexpr_f32_signed_zero_arrays`.
  - `libcudacxx_bit_cast_constexpr_array_wrong_signatures`: rejects wrong-size (`array<uint8_t, 7>` from `array<float, 2>`, `array<uint32_t, 3>` from `array<double, 2>`) and non-trivially-copyable `consteval` `bit_cast` controls.
  - `libcudacxx_bit_cast_constexpr_array_installed`: relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumer verifying `tools/check_core.py --package`, `ldd`, `-H` header isolation, replay, sign-flip, and compile-time controls.

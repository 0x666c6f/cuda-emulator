# `libcudacxx_bit_cast_array_words`

Standalone test-only CTest fixture verifying CUDA 13.5 C++20 `cuda::std::bit_cast` same-size array (`cuda::std::array`) and zero-padding aggregate (`PackedHeader`, `NestedAgg`, `Pair64`, `FourBytes`, `FloatPair`, `DoubleTag`) conversions in both build-tree and relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Coverage & Controls
- **32 cases** across 4 groups (`word_array_byte_order`, `aggregate_zero_pad_roundtrip`, `float_array_aggregate_specials`, `nested_arrays_and_const_sources`).
- **4 CTest targets** under `CUDA_EMULATOR_LIBCUDACXX`:
  - `libcudacxx_bit_cast_array_words_replay`: 32/32 exact across 4 warp schedules (`TOTAL=b8d99ce937eeb0f77547063d4db28e8d47ec4aba623778907a1650a51527fde4`).
  - `libcudacxx_bit_cast_array_words_byte_swap`: planted byte-swap control caught strictly in `word_array_byte_order`.
  - `libcudacxx_bit_cast_array_words_wrong_signatures`: rejects wrong-size (`array<uint8_t, 7>` from `uint64_t`, `PackedHeader` from `array<uint32_t, 3>`) and non-trivially-copyable (`NonTrivialAgg`) controls.
  - `libcudacxx_bit_cast_array_words_installed`: relocated C++20 `find_package(cuda_emulator REQUIRED CONFIG)` consumer verifying `tools/check_core.py --package`, `ldd`, `-H` header isolation, replay, byte-swap, and compile-time controls.

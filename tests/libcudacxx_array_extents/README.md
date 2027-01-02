# `<cuda/std/array>` Extent, Const-Element, Nested & CV/Ref Replay

Standalone CTest fixture verifying CUDA 13.5 `<cuda/std/array>` element access, multi-extent (`array<uint32_t, 1>`, `array<uint64_t, 5>`), const-element (`array<const uint32_t, 4>`, `array<const uint32_t, 0>`), nested (`array<array<uint32_t, 3>, 2>`), cv-qualified `tuple_size`/`tuple_element` traits, and free range accessors (`size`, `ssize`, `empty`, `data`, `cbegin`/`cend`/`crbegin`/`crend`, `distance`/`next`/`prev`) in both build-tree and relocated `find_package(cuda_emulator REQUIRED)` consumers.

## CTests
- `libcudacxx_array_extents_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_array_extents_off_by_one`: verifies `-DCUDA_EMU_ARRAY_EXT_FAULT_OFF_BY_ONE` is rejected strictly in `extents_and_nested`.
- `libcudacxx_array_extents_wrong_signatures`: verifies exact signatures compile and 3 compile-time wrong-extent/const-element controls (`WRONG_EXTENT_ASSIGN`, `MUTATE_CONST_ELEM`, `TOO_MANY_INIT`) are rejected.
- `libcudacxx_array_extents_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the off-by-one and compile-time controls across 4 schedules.

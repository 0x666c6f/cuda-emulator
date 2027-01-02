# `<cuda/barrier>` + `cuda::memcpy_async` Standalone GB10 Job 480 Replay

Standalone test-only CTest suite replaying all 6 bounded GB10 (`sm_121a`, CUDA 13.5, job 480) cases (**408 64-bit words**) for `cuda::memcpy_async` with `cuda::barrier` across four warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## Scope & Isolation
- Uses a test-local `overlay/` for deferred barrier-attached `cuda::memcpy_async` headers, keeping `emu/` core headers untouched (census delta 0) and keeping warp, `cuda::pipeline`, and `cuda::std::array` scope separate.
- Pinned compile flag: `-DCCCL_DISABLE_FP16_SUPPORT`.

## CTests
- `libcudacxx_memcpy_async_barrier_gb10`: compares all 6 job 480 cases (408 words) bit-for-bit against `golden.txt` across all 4 warp schedules.
- `libcudacxx_memcpy_async_barrier_guards`: verifies deferred completion and untouched 32-byte leading/trailing guard bytes across all 4 warp schedules.
- `libcudacxx_memcpy_async_barrier_wrong_guard`: verifies `-DCUDA_EMU_FAULT_WRONG_GUARD` is caught strictly in `['implicit_scopes_and_zero']` across all 4 warp schedules.
- `libcudacxx_memcpy_async_barrier_early_fault`: verifies `-DCUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY` is rejected across all 4 warp schedules.
- `libcudacxx_memcpy_async_barrier_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and runs all 4 replay and control checks across 4 schedules.

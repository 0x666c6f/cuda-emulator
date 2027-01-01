# `<cuda/pipeline>` Public Overload Replay

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/pipeline>` exact function-pointer and return-type signatures and runtime execution of `cuda::memcpy_async(group, T*, const T*, cuda::aligned_size_t<A>, cuda::pipeline<Scope>&)` (alongside `size_t`, `void*`, single-thread, `make_pipeline`, `pipeline_consumer_wait_prior<0>`, and `pipeline_producer_commit`) in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

## CTests
- `libcudacxx_pipeline_overloads_replay`: checks all 32 cases across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) against `golden.txt`.
- `libcudacxx_pipeline_overloads_wrong_bytes`: verifies `-DCUDA_EMU_PIPE_FAULT_WRONG_BYTE_COUNT` is caught strictly in `block_pipeline_group_aligned`.
- `libcudacxx_pipeline_overloads_wrong_overloads`: verifies exact signatures compile and 3 incompatible-overload controls (`UNDER_ALIGNED`, `WAIT_PRIOR_BLOCK_SCOPE`, `COMMIT_BLOCK_PIPELINE`) are rejected.
- `libcudacxx_pipeline_overloads_installed`: installs the built package into a temporary prefix, runs `tools/check_core.py --package`, builds an external `find_package(cuda_emulator)` consumer with 0 source-tree leaks (`CMakeCache.txt`, `ldd`, `-H`), and replays all 32 cases plus the wrong-byte and incompatible-overload controls across 4 schedules.

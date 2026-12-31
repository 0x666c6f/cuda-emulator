# `libcudacxx_optional_reset_lifetime`

Standalone test-only CTest fixture verifying CUDA 13.5 `<cuda/std/optional>` `reset()` lifetime semantics distinguishing one destruction of an engaged nontrivial value (`Tracked`, `MoveOnlyTracked`, nested `optional`) on first `reset()` from a no-op second `reset()` on an empty optional in both build-tree and relocated `find_package(cuda_emulator REQUIRED CONFIG)` consumers.

- **Exact replay (`libcudacxx_optional_reset_lifetime_replay`):** 32 words across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`) verified against frozen SHA-256 digests in `golden.txt`.
- **Skipped-destruction control (`libcudacxx_optional_reset_lifetime_missed_dtor`):** `-DCUDA_EMU_OPTRST_FAULT_MISSED_DTOR` omits the first `o.reset()` in case 0 and is caught strictly in `first_vs_second_reset`.
- **Compile controls (`libcudacxx_optional_reset_lifetime_wrong_signatures`):** verifies nontrivial destructor and `noexcept` `void reset()` traits and rejects `CUDA_EMU_OPTRST_FAULT_CONST`, `CUDA_EMU_OPTRST_FAULT_ARG`, and `CUDA_EMU_OPTRST_FAULT_NONVOID`.
- **Installed consumer (`libcudacxx_optional_reset_lifetime_installed`):** installs into an isolated prefix, runs `tools/check_core.py --package`, verifies zero source-tree links/header leaks, and replays all runtime and compile controls.

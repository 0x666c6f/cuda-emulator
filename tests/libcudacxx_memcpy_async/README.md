# cuda::memcpy_async with cuda::barrier

`cuda::memcpy_async` with a `cuda::barrier` compiles and defers its copy until a `wait`, `arrive_and_wait`, `wait_parity`, or successful `try_wait` / `try_wait_parity` observes phase completion.

- **Deferred semantics:** issuing `cuda::memcpy_async` poisons `[dst, dst + bytes)` with `0xA5` and records the copy against the barrier. `arrive()` alone does not commit the copy; `wait()` (or `arrive_and_wait()` / `wait_parity()` / successful `try_wait()`) commits the bytes.
- **Standalone CPU fixture:** `tests/libcudacxx_memcpy_async/check.cpp` + `check.py` verify:
  - completion after `arrive()` and `wait()` (destination stays poisoned after `arrive()` and matches `src` bit-for-bit after `wait()`),
  - untouched 64-byte leading and trailing guard regions across all six `cuda::memcpy_async` overloads (`T*`/`void*`, `size_t`/`cuda::aligned_size_t<16>`, single-thread/group, 0-byte copy, shared and global destinations, all four barrier scopes),
  - four consecutive rounds reusing the same barrier (`try_wait_parity_for`, `try_wait_for`, `arrive_and_wait`, `wait_parity`, two disjoint copies in one phase, and 32-lane cooperative groups with `arrive()` + `__syncthreads()` + `wait()`),
  - an early-completion control (`--early-fault`, compiled with `-DCUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY`), which copies eagerly inside `memcpy_async` and is caught by the fixture.

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda/include/cccl && cmake --build build --target libcudacxx_memcpy_async
ctest --test-dir build -R '^libcudacxx_memcpy_async' --output-on-failure --no-tests=error
```

## Combinations requiring a scheduler change

The emulator runs the lanes of a block as fibers on one host thread and only yields at emulator barriers (`__syncthreads`, `__syncwarp`, warp exchanges). Any `cuda::barrier` pattern where one lane blocks in `wait()` waiting for another lane or block that has not yet arrived stops cleanly with `a lane waits in libcu++ for another lane, which cannot run meanwhile`:

| Combination | Current behavior | Scheduler change required |
|---|---|---|
| Multi-lane `cuda::barrier<thread_scope_block>(N > 1)` with `bar.arrive_and_wait()` (no intervening `__syncthreads()`) | Stops on lane 0's `wait()` (`sched_block_arrive_wait`) | Fiber yield / park-unpark on `cuda::barrier::wait` |
| Producer-consumer split within a block (lane 0 calls `memcpy_async` + `arrive()`, lane 1 calls `wait` / `wait_parity` before lane 0 runs) | Stops when consumer runs before producer (`sched_producer_consumer`) | Fiber yield / park-unpark on `cuda::barrier::wait` |
| Multi-block `cuda::barrier<thread_scope_device>` / `thread_scope_system` with `expected > 1` under default sequential `emu::run_grid` | Stops on block 0's `wait()` (`sched_device_blocks`) | Concurrent blocks (`emu::blocks_together`) plus fiber yield if multiple lanes per block wait |
| SM90+ TMA / transaction-count barriers (`cp_async_bulk_*`, `arrive_tx`, `expect_tx`) | Not emulated (device-only PTX) | Dedicated mbarrier tx-count and bulk-copy emulation |

## CUDA 13.5 overload inventory (implicit vs explicit completion stages)

`tests/libcudacxx_memcpy_async/inventory.cpp` + `check.py --inventory` (CTest `libcudacxx_barrier_inventory`) verify compilation of every public `cuda::barrier`, `cuda::std::barrier`, `cuda::memcpy_async`, and `cuda::pipeline` form against both `nvcc 13.5 -arch=sm_121a` (device + host) and `g++` with the emulator headers, plus 7 negative overload/member controls:

| API family | Implicit completion (`__empty_completion`) | Explicit completion (`CustomComp`) | Checkable without scheduler wait support? |
|---|---|---|---|
| `cuda::std::barrier` | `arrive`, `wait`, `wait_parity`, `arrive_and_wait`, `arrive_and_drop`, `max` (`arrival_token = uint64_t`) | `arrive`, `wait`, `arrive_and_wait`, `arrive_and_drop`, `max` (`arrival_token = bool`; no `wait_parity`) | Yes for `expected == 1`, multi-count single-lane, or multi-lane with `__syncthreads()` before `wait()` |
| `cuda::barrier<system \| device>` | Same + ADL `init(b, n)` | Same + ADL `init(b, n)` and `init(b, n, comp)` | Yes for `expected == 1` or pre-arrived multi-lane; multi-block `expected > 1` needs concurrent blocks |
| `cuda::barrier<block>` | Specialization: adds `try_wait_for`, `try_wait_until`, `try_wait_parity_for`, `try_wait_parity_until` | Primary template: core methods + `init(b, n, comp)` only (no `wait_parity` or `try_wait_*`) | Yes for `expected == 1` or `arrive()` + `__syncthreads()` + `wait()`; multi-lane `arrive_and_wait()` needs fiber yield |
| `cuda::barrier<thread>` | Specialization: `init`, `arrive`, `wait`, `arrive_and_wait`, `arrive_and_drop`, `max` only (no `wait_parity`/`try_wait_*`; `arrival_token` typedef is private in CUDA 13.5) | Primary template: core methods + `init(b, n, comp)` | Yes (single-thread scope, never waits on another lane) |
| `cuda::memcpy_async(..., barrier&)` (6 overloads: `(group\|single) x (T*\|void*) x (size_t\|aligned_size_t)`) | Compiles in `nvcc` & emulator; deferred copy commits on `wait`/`wait_parity`/`try_wait_*` | Compiles in `nvcc` & emulator; copies synchronously (`async_contract_fulfillment::none`), matching CUDA 13.5 `__defer_non_smem_barrier` | Both implicit and explicit: yes (with `__syncthreads()` for multi-lane groups); bit-exact with GB10 (`gpuq` job 480) |
| `cuda::memcpy_async(..., pipeline&)` (6 overloads) + `make_pipeline` (4 overloads) + `pipeline_producer_commit` | Compiles in `nvcc` & emulator (`pipeline_producer_commit` takes implicit barrier only) | N/A (`pipeline` uses internal implicit barriers) | `pipeline<thread_scope_thread>`: yes (single-lane). Multi-lane `pipeline<thread_scope_block>`: requires scheduler wait support |
| `cuda::device::barrier_native_handle`, `barrier_arrive_tx`, `barrier_expect_tx`, `memcpy_async_tx` | Compiles in `nvcc 13.5 -arch=sm_121a` (`barrier<thread_scope_block>` only) | Not accepted (hardcoded to implicit `barrier<thread_scope_block>`) | No (device-only SM90+ PTX, hidden behind `_CCCL_CUDA_COMPILATION()`) |

## GB10 bit-exact capture (`gpuq` job 480)

`tests/libcudacxx_memcpy_async/gb10_cases.h` + `device.cu` + `gb10_check.cpp` + `golden.txt` capture 6 bounded cases (408 64-bit words) compiled with `nvcc 13.5 -arch=sm_121a` on Spark A GB10 and replay them bit for bit in the emulator across 4 warp schedules (`legacy`, `ascending`, `descending`, `interleaved:3`):

- **Implicit completion:** single-thread and 32-lane group overloads (`T*`/`void*` x `size_t`/`aligned_size_t<16>`), `thread_scope_block`/`thread`/`device`/`system`, 0-byte copy, and 32-byte leading (`0x5C`) + trailing (`0xC5`) guard bytes around every destination.
- **Explicit completion (`ExplicitStageComp`):** single-thread and 32-lane group overloads, all 4 scopes, `arrive_and_drop()`, 0-byte copy, guard bytes, and exact completion-stage invocation counters and signatures.
- **Wrong-guard control (`libcudacxx_memcpy_async_wrong_guard`):** flips 1 bit in the trailing guard under `-DCUDA_EMU_FAULT_WRONG_GUARD` and verifies `golden.txt` comparison catches it solely in `['implicit_scopes_and_zero']`.
- **Clean installed consumer (`libcudacxx_memcpy_async_installed`):** installs `cuda_emulator` into a temporary prefix, runs `tools/check_core.py --package`, builds a standalone `find_package(cuda_emulator REQUIRED CONFIG)` consumer with `NO_SYSTEM_FROM_IMPORTED ON` and zero source-tree references, and verifies all 6 job 480 cases (408 words) across 4 warp schedules, deferred completion + untouched guard bytes (`ma_cpu`), wrong-guard control (`ma_wrong_guard`), and early-completion control (`ma_early_fault`).

## Standalone `main` library dependencies (pinned & documented)

1. **`-DCCCL_DISABLE_FP16_SUPPORT` (pinned in CMake & installed consumer):** `emu/include/cuda_runtime_api.h` defines `CUDART_VERSION 13050`, causing CCCL's `<cuda/std/__cccl/extended_data_types.h>` to enable extended FP16/BF16/FP8/FP6 probes that expect `__half::__x` / `__nv_bfloat16::__x` and complete `__nv_fp8_e5m2` / `__nv_fp8_e8m0` / `__nv_fp6_e2m3` definitions. Defining `-DCCCL_DISABLE_FP16_SUPPORT` isolates `<cuda/barrier>` cleanly without `#220`.
2. **Scheduler-limit fail-closed aborts (`sched_block_arrive_wait`, `sched_producer_consumer`, `sched_device_blocks`):** require `#220`'s `emu/include/cuda/std/__thread/threading_support.h` to abort waiting lanes instead of spinning; skipped in this standalone fixture while `#220` and scheduler behavior remain untouched.

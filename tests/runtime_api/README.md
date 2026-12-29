# CUDA Runtime API core & Driver API tests

Tests for `emu/include/driver_types.h`, `emu/include/cuda_runtime_api.h`,
`emu/include/cuda.h`, `emu/runtime_state.h`, and `emu/runtime_core.cpp`.

## Targets

- `runtime_api_check` (`check_runtime.cpp`): Exercises all 74 Runtime API core
  declarations, C++ typed overloads in `cuda_runtime.h`, multi-threaded last-error
  isolation, `emu::rt` hooks shared with launch/device-property layers, and
  rejection of a copy whose source is both a `cudaArray_t` and memory.
- `runtime_api_check_races` (`check_runtime.cpp` linked with `cuda_emulator::races`):
  Confirms runtime code links and passes cleanly alongside the opt-in race checker.
- `driver_api_check` (`check_driver.cpp`): Exercises all 98 canonical Driver API
  declarations (plus `_v2`/`_v3`/`_v4` variants), pre-`cuInit` gating, primary and
  explicit contexts, 1D/2D/3D memory copies and memset alignment checks, pointer
  attributes, streams/events/callbacks, fail-closed `CUarray` rejection, and
  Runtime/Driver interoperability.
- `runtime_driver_gb10_parity` (`gb10_parity_sample.cu`, `gb10_golden.json`, `check_parity.py`):
  Compiles the unchanged CUDA host + kernel program `gb10_parity_sample.cu` on the
  CPU emulator (`cpu_shared_init.cpp` provides the emulator's 4 KiB shared-memory
  guard buffer without modifying the `.cu` source) and checks all 8 SHA-256 digests
  (167 `CUdevice_attribute` values, 139 Runtime error strings, 106 Driver error
  strings, 5 kernel/memory output buffers) and 95 API state/return-code fields
  bit-for-bit against the NVIDIA GB10 (`sm_121a`) capture in `gb10_golden.json`.
  Also runs 5 deliberately injected negative controls and strict C11 header checks
  in both include orders.

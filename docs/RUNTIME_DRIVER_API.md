# CUDA Runtime API Core and Driver API

This document publishes the CUDA 13.5 host Runtime API (`cuda_runtime_api.h`) and
Driver API (`cuda.h`) denominators, current emulator coverage, measured NVIDIA GB10
(`sm_121a`) hardware semantics, fail-closed boundaries, and the internal interface
shared with kernel-launch and device-property layers.

All API 1 declarations in [cuda_runtime.h](../emu/include/cuda_runtime.h) and ABI 2
compatibility remain unchanged ([tests/api.cpp](../tests/api.cpp)).

## Published CUDA 13.5 Denominator and Coverage

Measured by [tools/runtime_census.py](../tools/runtime_census.py) against the
CUDA 13.5 toolkit headers (`cuda_runtime_api.h` and `cuda.h`). Nothing is excluded
from the denominator.

### Runtime API (`cuda_runtime_api.h`): 110 / 338 unique names (before: 74 / 338)

Toolkit raw declarations: 415 across 338 unique `CUDARTAPI` names.

| Owner | Family | Before | After | Denominator |
|---|---|---:|---:|---:|
| Runtime Core | Error Strings | 2 | 2 | 2 |
| Runtime Core | Device & Version Management | 19 | 22 | 35 |
| Runtime Core | Memory Allocation, Copies & Queries | 30 | 56 | 68 |
| Runtime Core | Streams & Host Callbacks | 15 | 20 | 30 |
| Runtime Core | Events | 8 | 8 | 12 |
| Runtime Core (Ext) | CUDA Graphs | 0 | 0 | 99 |
| Runtime Core (Ext) | IPC, Peer, External, GreenCtx, Library & Logs | 0 | 2 | 37 |
| Runtime Core (Ext) | Other Runtime | 0 | 0 | 1 |
| Launch & Devices | Error Query (`cudaGetLastError`, `cudaPeekAtLastError`) | 0 | 0 | 2 |
| Launch & Devices | Device Properties & Attributes (`cudaGetDeviceProperties*`, `cudaDeviceGetAttribute`) | 0 | 0 | 2 |
| Launch & Devices | Launch, Function Attributes & Occupancy | 0 | 0 | 16 |
| Texture / Surface | Texture, Surface & Arrays | 0 | 0 | 34 |
| **Total** | | **74** | **110** | **338** |

`cuda_runtime.h` also provides CUDA 13.5's C++ typed template wrappers for
`cudaMalloc`, `cudaMallocHost`, `cudaHostAlloc`, `cudaMallocManaged`,
`cudaMallocPitch`, `cudaMallocAsync`, `cudaMallocFromPoolAsync`, `cudaGetSymbolAddress`,
`cudaGetSymbolSize`, `cudaMemcpyToSymbol*`, and `cudaMemcpyFromSymbol*`.

### Driver API (`cuda.h`): 152 / 487 canonical names (before: 98 / 487)

Toolkit raw declarations: 685 across 544 unique symbols and 487 canonical
(`_vN`/`_ptsz`/`_ptds`-normalized) `CUDAAPI` names.

| Owner | Family | Before | After | Denominator |
|---|---|---:|---:|---:|
| Driver Core | Driver Errors | 2 | 2 | 2 |
| Driver Core | Driver Init & Version | 2 | 3 | 4 |
| Driver Core | Driver Devices, Attributes & Primary Context | 14 | 20 | 35 |
| Driver Core | Driver Contexts | 17 | 24 | 29 |
| Driver Core | Driver Memory, Copies & Pointers | 43 | 73 | 104 |
| Driver Core | Driver Streams & Host Callbacks | 13 | 23 | 35 |
| Driver Core | Driver Events | 7 | 7 | 7 |
| Driver Core (Ext) | Driver Graphs | 0 | 0 | 92 |
| Driver Core (Ext) | Driver IPC, External, GreenCtx, TensorMap & Diag | 0 | 0 | 62 |
| Launch & Devices / Ext | Driver Modules, Kernels, Launch & Occupancy | 0 | 0 | 67 |
| Texture / Surface | Driver Texture, Surface & Arrays | 0 | 0 | 50 |
| **Total** | | **98** | **152** | **487** |

## Measured NVIDIA GB10 (`sm_121a`) Hardware Semantics

Behavior was probed directly on an NVIDIA GB10 (CUDA 13.5 runtime `13050`, driver `13000`)
and verified bit-for-bit by compiling [tests/runtime_api/gb10_parity_sample.cu](../tests/runtime_api/gb10_parity_sample.cu)
and [tests/runtime_api/gb10_parity_ext.cu](../tests/runtime_api/gb10_parity_ext.cu)
unchanged with both `nvcc -arch=sm_121a` and the CPU emulator ([tests/runtime_api/gb10_golden.json](../tests/runtime_api/gb10_golden.json), [tests/runtime_api/gb10_golden_ext.json](../tests/runtime_api/gb10_golden_ext.json)):

- **Device identity and attributes:** `"NVIDIA GB10"`, compute capability 12.1, 48 SMs,
  warp size 32, total memory `130594021376` bytes, PCI bus ID `"000F:01:00.0"`,
  stream priority range `[0, -5]`, default device flags `cudaDeviceMapHost` (`8`),
  primary context default flags `0`, context API version `3020`, default shared-memory
  bank config `cudaSharedMemBankSizeFourByte` (`1`), cache config `cudaFuncCachePreferNone` (`0`),
  and all 167 `CUdevice_attribute` query codes (`0..162`, including `CUDA_ERROR_INVALID_VALUE`
  for unsupported codes `148..161`).
- **Device limits:** `StackSize = 1024`, `PrintfFifoSize = 2359296`, `MallocHeapSize = 8388608`,
  `DevRuntimeSyncDepth` returns `cudaErrorUnsupportedLimit` (`215`),
  `DevRuntimePendingLaunchCount = 2048`, `MaxL2FetchGranularity = 64`,
  `PersistingL2CacheSize = 4718592`.
- **Error strings:** All 139 `cudaError_t` names/descriptions (unknown -> `"unrecognized error code"`)
  and all 106 `CUresult` names/descriptions (unknown or driver-13.0-absent 13.5 codes `47, 227, 917, 918, 919`
  -> `CUDA_ERROR_INVALID_VALUE`).
- **Allocation & pitch rules:**
  - `cudaMalloc(&p, 0)` succeeds and sets `p = nullptr`; `cuMemAlloc(&d, 0)` returns `CUDA_ERROR_INVALID_VALUE`.
  - `cudaFree` / `cuMemFree` on stack, offset, host-pinned, or double-freed pointers returns `cudaErrorInvalidValue` (`1`).
  - `cudaMallocPitch` / `cuMemAllocPitch` align pitch to **512 bytes**. `cuMemAllocPitch` rejects
    `ElementSizeBytes` outside `{4, 8, 16}` and zeroes `*pPitch` on error.
  - `cudaMemcpy2D` with `width > pitch` returns `cudaErrorInvalidPitchValue` (`12`);
    `cudaMemset2D` with `width > pitch` returns `cudaErrorInvalidValue` (`1`).
  - `cudaPointerGetAttributes` returns exact offset pointers in `devicePointer`, and for unregistered
    pageable pointers on GB10 UMA returns `cudaSuccess` with `type = cudaMemoryTypeUnregistered`,
    `device = -1`, `devicePointer = ptr`, `hostPointer = ptr`.
  - `cuMemGetAddressRange` resolves offset pointers to base and size, and zeroes outputs while
    returning `CUDA_ERROR_NOT_FOUND` (`500`) for unknown addresses.
  - `cuMemsetD16` and `cuMemsetD32` require 2-byte and 4-byte alignment respectively.
- **Streams, events & callbacks:**
  - Built-in streams (`0`, `cudaStreamLegacy`, `cudaStreamPerThread`) have `cudaStreamGetId(0) == 7`
    and cannot be destroyed (`cudaErrorInvalidResourceHandle`, `400`).
  - `cudaEventElapsedTime` returns signed milliseconds (`elapsed(b, a) == -elapsed(a, b)`,
    `elapsed(a, a) == 0.0f`), `cudaErrorInvalidResourceHandle` (`400`) on unrecorded, null, or
    `cudaEventDisableTiming` events, and `cudaErrorInvalidValue` (`1`) on null `ms`.
  - Inside `cudaLaunchHostFunc` / `cudaStreamAddCallback`, `cudaGetDeviceCount` succeeds (`0`)
    while synchronizing/allocating runtime calls and Driver API calls return `cudaErrorNotPermitted` /
    `CUDA_ERROR_NOT_PERMITTED` (`800`).
  - Driver API calls before `cuInit(0)` return `CUDA_ERROR_NOT_INITIALIZED` (`3`).
- **Stream-ordered memory pools (`cudaMemPool*`, `cuMemPool*`):**
  - Default device pool cannot be destroyed (`cudaErrorInvalidValue`, `1`); reuse attributes
    (`ReuseFollowEventDependencies`, `ReuseAllowOpportunistic`, `ReuseAllowInternalDependencies`)
    default to `[1, 1, 1]`; `ReleaseThreshold` defaults to `0`; setting `UsedMemHigh` to nonzero
    returns `cudaErrorInvalidValue` (`1`), while setting `0` resets the high-water mark to current usage.
  - `cudaMemPoolGetAccess` on the default pool for device 0 returns `cudaMemAccessFlagsProtReadWrite` (`3`).
- **Driver virtual memory management (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`):**
  - `cuMemGetAllocationGranularity` returns **2,097,152 bytes (2 MiB)** for both `MINIMUM` and `RECOMMENDED`.
  - Unaligned sizes in `cuMemCreate` fail with `CUDA_ERROR_INVALID_VALUE` (`1`).
  - Backed by POSIX `memfd_create` + `ftruncate` + `mmap(MAP_SHARED|MAP_FIXED)` + `mprotect`,
    providing true dual-VA aliasing (writes through alias 0 are immediately visible through alias 1,
    verified bit-for-bit against GB10). `cuMemGetAccess` returns `0` (`PROT_NONE`) before `cuMemSetAccess`
    and `3` (`PROT_READWRITE`) after; `cuMemRetainAllocationHandle` returns the same handle and increments its refcount.
- **Managed range queries & stream attributes (`cudaMemAdvise*`, `cudaMemRangeGetAttribute*`, `cudaStreamGetAttribute`):**
  - Default range attributes are `ReadMostly = 0`, `PreferredLocation = -2` (`cudaInvalidDeviceId`),
    `AccessedBy = -2`, `LastPrefetchLocation = -2`; after `cudaMemAdvise` they report `[1, 0, 0]`.
  - `cudaStreamGetAttribute(cudaStreamAttributeSynchronizationPolicy)` defaults to `-1` until set;
    `cudaStreamCopyAttributes` copies policy and access-policy window state.
- **Stream memory ops (`cuStreamWriteValue32/64`, `cuStreamWaitValue32/64`, `cuStreamBatchMemOp`):**
  - Atomic writes and waits execute synchronously on the stream; unsatisfied waits fail closed
    with `CUDA_ERROR_TIMEOUT` (`901`) rather than hanging.
- **Driver entry-point lookup (`cuGetProcAddress*`, `cudaGetDriverEntryPoint*`) & single-GPU P2P:**
  - `cuGetProcAddress_v2` with non-null `symbolStatus` returns `CUDA_SUCCESS` (`0`) with
    `*pfn = nullptr` and `*symbolStatus = 1` (not found) or `2` (version not found).
  - On single-GPU GB10, `cudaDeviceGetP2PAttribute(0, 0)` returns `101` (`cudaErrorInvalidDevice`),
    `cudaDeviceEnablePeerAccess(0, 0)` / `cuCtxEnablePeerAccess(self, 0)` returns `217` (`PeerAccessUnsupported`),
    and `cudaDeviceDisablePeerAccess(0)` / `cuCtxDisablePeerAccess(self)` returns `705` (`PeerAccessNotEnabled`).

## Fail-Closed Boundaries

- **CUDA arrays (`cudaArray_t`, `CUarray`):** Owned by Texture/Surface lanes. Passing a non-null
  `srcArray`/`dstArray` to `cudaMemcpy3D*` or `CU_MEMORYTYPE_ARRAY` to `cuMemcpy2D*`/`cuMemcpy3D*`
  fails closed with `cudaErrorNotSupported` / `CUDA_ERROR_NOT_SUPPORTED` (`801`).
- **Stale handles:** Stream, event, and explicit context handles are monotonically allocated and
  never recycled, so destroyed handles fail closed with `cudaErrorInvalidResourceHandle` /
  `CUDA_ERROR_INVALID_HANDLE` (`400`) or `CUDA_ERROR_INVALID_CONTEXT` (`201`).
- **Header cleanliness:** `driver_types.h`, `cuda_runtime_api.h`, and `cuda.h` compile cleanly as
  both strict C11 and C++17 in either include order.

## Internal Contract with Launch & Device Properties (`emu/runtime_state.h`)

To keep kernel launch (`<<<>>>`, `cudaLaunchKernel`, `cudaLaunchKernelExC`, `cudaConfigureCall`,
`cudaFuncSetAttribute`, occupancy), `cudaGetDeviceProperties`, `cudaDeviceGetAttribute`, and
`cudaGetLastError`/`cudaPeekAtLastError` cleanly decoupled from the runtime core, [emu/runtime_state.h](../emu/runtime_state.h)
exposes `namespace emu::rt` without pulling C++ STL headers (safe behind `CUDA_EMU_NOINLINE`):

- `emu::rt::record_error(cudaError_t)` / `peek_last_error()` / `take_last_error()` / `set_last_error(cudaError_t)` — thread-local Runtime API last-error slot updated by every failing runtime call.
- `emu::rt::ensure_initialized()` / `current_device()` — ensures the emulated GB10 primary context is active and returns the calling thread's device ordinal.
- `emu::rt::validate_stream(cudaStream_t)` — validates `0`, `cudaStreamLegacy`, `cudaStreamPerThread`, or any live user stream handle.
- `emu::rt::device_attribute(int device, int attr, int* value)` / `device_name(int)` / `device_total_mem(int)` / `device_pci_bus_id(int)` — shared GB10 hardware table so `cudaGetDeviceProperties` and `cudaDeviceGetAttribute` agree bit-for-bit with `cuDeviceGetAttribute`.
- `emu::rt::in_host_callback()` — lets launch APIs reject re-entrant launches from host callbacks with `cudaErrorNotPermitted`.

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

### Runtime API (`cuda_runtime_api.h`): 281 / 338 unique names (before: 276 / 338)

Toolkit raw declarations: 415 across 338 unique `CUDARTAPI` names.

| Owner | Family | Before | After | Denominator |
|---|---|---:|---:|---:|
| Runtime Core | Error Strings | 2 | 2 | 2 |
| Runtime Core | Device & Version Management | 34 | 34 | 35 |
| Runtime Core | Memory Allocation, Copies & Queries | 68 | 68 | 68 |
| Runtime Core | Streams & Host Callbacks | 30 | 30 | 30 |
| Runtime Core | Events | 12 | 12 | 12 |
| Runtime Core (Ext) | CUDA Graphs & Graphics Interop | 92 | 97 | 99 |
| Runtime Core (Ext) | IPC, Peer, External, GreenCtx, Library & Logs | 37 | 37 | 37 |
| Runtime Core (Ext) | Other Runtime (`cudaGetKernel`) | 1 | 1 | 1 |
| Launch & Devices | Error Query (`cudaGetLastError`, `cudaPeekAtLastError`) | 0 | 0 | 2 |
| Launch & Devices | Device Properties & Attributes (`cudaGetDeviceProperties*`, `cudaDeviceGetAttribute`) | 0 | 0 | 2 |
| Launch & Devices | Launch, Function Attributes & Occupancy | 0 | 0 | 16 |
| Texture / Surface | Texture, Surface & Arrays | 0 | 0 | 34 |
| **Total** | | **276** | **281** | **338** |

The two Runtime graph kernel attribute accessors require the shared `cudaLaunchAttributeID` and
`cudaLaunchAttributeValue` definitions from the Launch & Devices lane. The Driver graph kernel
attribute accessors use the Driver types and are available.

`cuda_runtime.h` also provides all 40 Lane 6 CUDA 13.5 C++ typed and convenience
overloads: `cudaEventCreate(ev, flags)`, `cudaMalloc`, `cudaMallocHost` (`void**` and `T**`),
`cudaHostAlloc`, `cudaHostGetDevicePointer`, `cudaMallocManaged`, `cudaMallocPitch`,
`cudaMallocAsync` (`void**` and `T**`), `cudaMallocFromPoolAsync`, `cudaStreamAttachMemAsync`,
`cudaMemcpyAsync(..., cudaMemcpyAttributes*, stream)`, `cudaMemcpyBatchAsync` (6- and 8-arg),
`cudaMemPrefetchBatchAsync` (6- and 8-arg), `cudaMemDiscardAndPrefetchBatchAsync` (6- and 8-arg),
`cudaGetSymbolAddress`, `cudaGetSymbolSize`, `cudaMemcpyToSymbol*`, `cudaMemcpyFromSymbol*`,
`cudaGraphInstantiate` (5-arg), `cudaGraphExecUpdate` (4-arg), `cudaUserObjectCreate` (typed
destructor overloads), `cudaGetKernel`, `cudaLibraryGetGlobal`, `cudaLibraryGetManaged`,
`cudaLibraryGetUnifiedFunction`, and the 6 `cudaGraph*MemcpyNode*ToSymbol`/`FromSymbol` graph wrappers.

### Driver API (`cuda.h`): 413 / 487 canonical names (before: 382 / 487; + `cuLaunchHostFunc_v2`)

Note: `cuLaunchHostFunc_v2` (CUDA 13.5, `CUhostTaskSyncMode`) is declared, implemented,
registered in `cuGetProcAddress_v2` (version `13050`), and tested alongside `cuLaunchHostFunc`
(the census normalizes `_v2` suffixes on function declarations to `cuLaunchHostFunc`).

Toolkit raw declarations: 685 across 544 unique symbols and 487 canonical
(`_vN`/`_ptsz`/`_ptds`-normalized) `CUDAAPI` names.

| Owner | Family | Before | After | Denominator |
|---|---|---:|---:|---:|
| Driver Core | Driver Errors | 2 | 2 | 2 |
| Driver Core | Driver Init & Version | 4 | 4 | 4 |
| Driver Core | Driver Devices, Attributes & Primary Context | 35 | 35 | 35 |
| Driver Core | Driver Contexts | 29 | 29 | 29 |
| Driver Core | Driver Memory, Copies & Pointers | 96 | 96 | 104 |
| Driver Core | Driver Streams & Host Callbacks | 34 | 34 | 35 |
| Driver Core | Driver Events | 7 | 7 | 7 |
| Driver Core (Ext) | Driver Graphs & Graphics Interop | 85 | 92 | 92 |
| Driver Core (Ext) | Driver IPC, External, GreenCtx, TensorMap, Endpoints & Diag | 60 | 60 | 62 |
| Driver / Launch & Devices | Driver Modules, Libraries, Linker, Functions & Occupancy (54) / Launch | 30 | 54 | 67 |
| Texture / Surface | Driver Texture, Surface & Arrays | 0 | 0 | 50 |
| **Total** | | **382** | **413** | **487** |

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
  - Advice is kept for pages of 4 KB, with the locations, errors and range rules of a GB10 (`tests/driver_managed_advice`).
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
- **CUDA Graphs, Stream Capture, Batch Memory & Device Capabilities (`tests/runtime_api/gb10_golden_graphs.json`):**
  - `cudaGraphAddDependencies` permits adding a cycle edge to a template graph (`0`) and rejects cycles at
    `cudaGraphInstantiate` (`1`, `InvalidStructure`); self-edges, duplicate edges, cross-graph edges, and
    removing missing edges fail immediately with `1` (`cudaErrorInvalidValue`).
  - `cudaGraphClone` succeeds on graphs without allocation nodes and returns `801` (`cudaErrorNotSupported`)
    when the graph contains `MemAlloc`/`MemFree` nodes. `cudaGraphAddChildGraphNode` deep-clones the child
    graph into an owned handle distinct from the input handle.
  - `cudaGraphNodeGetEnabled`/`cudaGraphNodeSetEnabled` succeed on `Kernel`, `Memcpy`, and `Memset` nodes
    and return `1` (`cudaErrorInvalidValue`) on `Empty`, `Host`, `ChildGraph`, `EventRecord`, `EventWait`,
    and `MemAlloc` nodes.
  - `cudaGraphExecUpdate` returns `910` (`cudaErrorGraphExecUpdateFailure`) with `TopologyChanged` (`2`) or
    `NodeTypeChanged` (`3`) on structural mismatches and updates parameters in-place (`0`) when matched.
  - `cudaGraphDebugDotPrint` writes Graphviz DOT and returns `304` (`cudaErrorOperatingSystem`) on invalid paths.
  - Stream capture rejects legacy stream `0` (`900`), leaves `id_out` untouched when status is `None`,
    propagates multi-stream fork/join dependency sets through internal `cudaEventRecord`/`cudaStreamWaitEvent`
    (4 nodes / 4 edges for the fork-join pattern), transitions to `Invalidated` (`2`) on forbidden sync (`900`),
    and returns `901` (`cudaErrorStreamCaptureInvalidated`) from `cudaStreamEndCapture` (and `401` when not capturing).
  - `cuCtxGetExecAffinity` reports `48` SMs (`cuDeviceGetExecAffinitySupport` = `0`), `cuDeviceGetLuid`
    returns `801` (`CUDA_ERROR_NOT_SUPPORTED` on Linux), `cuDeviceGetTexture1DLinearMaxWidth` returns `1073741824`,
    `cudaDeviceGetHostAtomicCapabilities` returns `0` across all 13 operations, `cudaDeviceGetP2PAtomicCapabilities`
    returns `101` (`cudaErrorInvalidDevice`), and `cudaDeviceFlushGPUDirectRDMAWrites`/`cuFlushGPUDirectRDMAWrites` return `0`.
- **Shareable MemPool/VMM Handles, Green Contexts, IPC, External Memory/Semaphores, Logs & Coredump (`tests/runtime_api/gb10_golden_ipc_green.json`):**
  - `cudaMemPoolExportToShareableHandle` / `cuMemExportToShareableHandle` export real POSIX `memfd_create`
    file descriptors (`POSIX_FILE_DESCRIPTOR`); `ImportFromShareableHandle` accepts `(void*)(uintptr_t)fd`
    and returns `999` (`cudaErrorUnknown`) on invalid fds. Imported MemPools reject `cudaMallocFromPoolAsync`
    and `cudaDeviceSetMemPool` with `1` (`cudaErrorInvalidValue`), while `cudaMemPoolExportPointer`/
    `cudaMemPoolImportPointer` and imported VMM handles share live physical pages across distinct VAs.
  - `cuDeviceGetDevResource(0, SM)` reports `smCount = 48`, `minSmPartitionSize = 8`, `smCoscheduledAlignment = 8`,
    and returns `914` (`InvalidResourceType`) for `INVALID`/`WORKQUEUE_CONFIG`. `cuDevSmResourceSplitByCount`
    matches GB10's exact partitioning for both default coscheduled splits (`min<=8` -> 4x8 + 16 rem, `min=16` -> 3x16,
    `min=24` -> 2x24, `min>48` -> `915`) and `IGNORE_SM_COSCHEDULING` (2-SM TPC granularity, 24x2 up to 1x48).
  - On Green Context streams, `cuStreamGetGreenCtx` returns the green context, `cuStreamGetCtx` returns the
    green context's `CUcontext`, and `cuStreamGetCtx_v2` returns `(primary_ctx, green_ctx)`; ordinary streams
    return `(ctx, nullptr)`. `cudaExecutionCtxDestroy` rejects the primary execution context with `1`.
  - Same-process `cudaIpcOpenMemHandle` / `cudaIpcOpenEventHandle` return `201` (`cudaErrorDeviceUninitialized` /
    `CUDA_ERROR_INVALID_CONTEXT`), `cudaIpcGetEventHandle` on non-interprocess events returns `400`, and
    `cudaIpcCloseMemHandle` on non-IPC pointers returns `1`.
  - `cudaImportExternalMemory` / `cudaImportExternalSemaphore` support POSIX `OPAQUE_FD` (real `mmap` views and
    binary/timeline semaphores, including CUDA Graph Signal/Wait nodes and stream capture), returning `999` on
    invalid fd `-1` and failing closed with `801` on non-POSIX handle types.
  - `cuLogs*` / `cudaLogs*` track real error log entries and callbacks (`DumpToMemory(nullptr)` -> `1`, bad file
    path -> `1`); `cuCoredumpGetAttributeGlobal` matches GB10's exact sizes and defaults (`TRIGGER_HOST = true`,
    bool attributes strictly `size == 1`, `GENERATION_FLAGS` strictly `size == 4`). Single-GPU fabric queries
    (`cuDeviceGetCliqueCount`/`Info`, `cuDeviceGetFabricClusterUuid`) fail closed with `801`.
- **TMA `CUtensorMap` Encoding, Multicast, Checkpoint & Single-GPU Fail-Closed Diagnostics (`tests/runtime_api/gb10_golden_tensormap.json`):**
  - `cuTensorMapEncodeTiled` encodes 128-byte aligned `CUtensorMap` descriptors with `opaque[0] == (uint64_t)globalAddress`
    matching GB10 hardware, accepting all 16 CUDA 13.5 data types (including Blackwell `16U4`/`16U6`) and all 7 swizzle
    modes, enforcing 16-byte address/stride alignment, non-null `globalStrides` even for rank 1, `boxDim` in `1..256`,
    `elementStrides` in `1..8`, swizzle byte-width caps, and float-only OOB NaN fill.
  - `cuTensorMapReplaceAddress` modifies only `opaque[0]` and rejects unaligned or null addresses (`1`);
    `cuTensorMapSetAllocationClass` enforces CUDA 13.5's `outAllocClass` initialization and SMALL/LARGE selection.
  - `cuCheckpointProcessGetState` returns `CU_PROCESS_STATE_RUNNING` (`0`) for live PIDs and `304`
    (`CUDA_ERROR_OPERATING_SYSTEM`) for missing PIDs; `cuCheckpointProcessUnlock` on a running process returns `401`.
  - `cuMulticast*`, `cuMemBatchDecompressAsync`, `cuFabricCpyBatchAsync`, `cuStreamBeginCaptureToCig`, and
    `cuDeviceGetNvSciSyncAttributes`/`cudaDeviceGetNvSciSyncAttributes` fail closed with `801` (`NOT_SUPPORTED`),
    matching GB10; `cuGetExportTable`/`cudaGetExportTable` return `1` for unknown UUIDs.
- **Graphics Interop & CUDA 13.5 Logical Endpoints (`tests/runtime_api/gb10_golden_graphics_endpoints.json`):**
  - All 7 Runtime (`cudaGraphics*`) and 7 Driver (`cuGraphics*`) Graphics Interop entry points match GB10's
    measured behavior: Driver calls before `cuInit` return `3` (`NOT_INITIALIZED`); host-callback Runtime calls
    return `800` (`NOT_PERMITTED`); `MapResources`/`UnmapResources` return `1` (`INVALID_VALUE`) for `count <= 0`
    (even `count == 0` with non-null `resources`) or null `resources` and `400` (`INVALID_HANDLE`) for null/invalid
    handles without invalidating active stream capture; `GetMappedPointer` explicitly zeroes non-null output
    pointer and size before returning `400`, whereas `GetMappedArray`/`GetMappedMipmappedArray` leave outputs untouched.
  - All 12 CUDA 13.5 Driver Logical Endpoint APIs (`cuLogicalEndpoint*`, exact struct sizes `4`/`64`/`24`) support
    the full single-GPU `UNICAST` lifecycle (ID range reserve/release, `GetLimits` = 2 MiB alignment / `total_mem`,
    VMM `BindMem`/`BindAddr` with overlap and alignment enforcement, enclosing-range `Unbind`, and `Query`) while
    failing closed with `801` (`NOT_SUPPORTED`) on multi-GPU `MULTICAST` and `FABRIC` IPC.

## Fail-Closed Boundaries

- **CUDA arrays (`cudaArray_t`, `CUarray`):** `cudaMemcpy3D*` copies to and from the arrays of
  [texture objects](CUDA_SCOPE.md#opt-in-texture-objects). Passing `CU_MEMORYTYPE_ARRAY` to `cuMemcpy2D*`/`cuMemcpy3D*`
  fails closed with `CUDA_ERROR_NOT_SUPPORTED` (`801`).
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

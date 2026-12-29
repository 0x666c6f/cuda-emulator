/* runtime_core.cpp — host-side CUDA 13.5 Runtime API core and Driver API implementation (Lane 6).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hardware attributes, limits, pitch alignment, and error strings were captured directly on an
 * NVIDIA GB10 (sm_121a) with CUDA 13.5. Runtime and Driver APIs share one thread-safe state.
 */
#define CUDA_EMU_NO_KERNEL

#include <chrono>
#include <map>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "cuda.h"
#include "cuda_runtime_api.h"
#include "runtime_state.h"

namespace {

struct ErrorEntry {
  int code;
  const char* name;
  const char* desc;
};

static const ErrorEntry kRtErrors[] = {
  {0, "cudaSuccess", "no error"},
  {1, "cudaErrorInvalidValue", "invalid argument"},
  {2, "cudaErrorMemoryAllocation", "out of memory"},
  {3, "cudaErrorInitializationError", "initialization error"},
  {4, "cudaErrorCudartUnloading", "driver shutting down"},
  {5, "cudaErrorProfilerDisabled", "profiler disabled while using external profiling tool"},
  {6, "cudaErrorProfilerNotInitialized", "profiler not initialized: call cudaProfilerInitialize()"},
  {7, "cudaErrorProfilerAlreadyStarted", "profiler already started"},
  {8, "cudaErrorProfilerAlreadyStopped", "profiler already stopped"},
  {9, "cudaErrorInvalidConfiguration", "invalid configuration argument"},
  {10, "cudaErrorVersionTranslation", "Driver is newer than runtime and returned parameters the runtime cannot process"},
  {12, "cudaErrorInvalidPitchValue", "invalid pitch argument"},
  {13, "cudaErrorInvalidSymbol", "invalid device symbol"},
  {16, "cudaErrorInvalidHostPointer", "invalid host pointer"},
  {17, "cudaErrorInvalidDevicePointer", "invalid device pointer"},
  {18, "cudaErrorInvalidTexture", "invalid texture reference"},
  {19, "cudaErrorInvalidTextureBinding", "texture is not bound to a pointer"},
  {20, "cudaErrorInvalidChannelDescriptor", "invalid channel descriptor"},
  {21, "cudaErrorInvalidMemcpyDirection", "invalid copy direction for memcpy"},
  {22, "cudaErrorAddressOfConstant", "invalid address of constant"},
  {23, "cudaErrorTextureFetchFailed", "fetch from texture failed"},
  {24, "cudaErrorTextureNotBound", "cannot fetch from a texture that is not bound"},
  {25, "cudaErrorSynchronizationError", "incorrect use of __syncthreads()"},
  {26, "cudaErrorInvalidFilterSetting", "linear filtering not supported for non-float type"},
  {27, "cudaErrorInvalidNormSetting", "read as normalized float not supported for data type"},
  {28, "cudaErrorMixedDeviceExecution", "device emulation mode and device execution mode cannot be mixed"},
  {31, "cudaErrorNotYetImplemented", "feature not yet implemented"},
  {32, "cudaErrorMemoryValueTooLarge", "memory size or pointer value too large to fit in 32 bit"},
  {34, "cudaErrorStubLibrary", "CUDA driver is a stub library"},
  {35, "cudaErrorInsufficientDriver", "CUDA driver version is insufficient for CUDA runtime version"},
  {36, "cudaErrorCallRequiresNewerDriver", "API call is not supported in the installed CUDA driver"},
  {37, "cudaErrorInvalidSurface", "invalid surface reference"},
  {43, "cudaErrorDuplicateVariableName", "duplicate global variable looked up by string name"},
  {44, "cudaErrorDuplicateTextureName", "duplicate texture looked up by string name"},
  {45, "cudaErrorDuplicateSurfaceName", "duplicate surface looked up by string name"},
  {46, "cudaErrorDevicesUnavailable", "CUDA-capable device(s) is/are busy or unavailable"},
  {49, "cudaErrorIncompatibleDriverContext", "incompatible driver context"},
  {52, "cudaErrorMissingConfiguration", "__global__ function call is not configured"},
  {53, "cudaErrorPriorLaunchFailure", "unspecified launch failure in prior launch"},
  {65, "cudaErrorLaunchMaxDepthExceeded", "launch would exceed maximum depth of nested launches"},
  {66, "cudaErrorLaunchFileScopedTex", "launch failed because kernel uses unsupported, file-scoped textures (texture objects are supported)"},
  {67, "cudaErrorLaunchFileScopedSurf", "launch failed because kernel uses unsupported, file-scoped surfaces (surface objects are supported)"},
  {68, "cudaErrorSyncDepthExceeded", "cudaDeviceSynchronize failed because caller's grid depth exceeds cudaLimitDevRuntimeSyncDepth"},
  {69, "cudaErrorLaunchPendingCountExceeded", "launch failed because launch would exceed cudaLimitDevRuntimePendingLaunchCount"},
  {98, "cudaErrorInvalidDeviceFunction", "invalid device function"},
  {100, "cudaErrorNoDevice", "no CUDA-capable device is detected"},
  {101, "cudaErrorInvalidDevice", "invalid device ordinal"},
  {102, "cudaErrorDeviceNotLicensed", "device doesn't have valid Grid license"},
  {103, "cudaErrorSoftwareValidityNotEstablished", "integrity checks failed"},
  {127, "cudaErrorStartupFailure", "startup failure in cuda runtime"},
  {200, "cudaErrorInvalidKernelImage", "device kernel image is invalid"},
  {201, "cudaErrorDeviceUninitialized", "invalid device context"},
  {205, "cudaErrorMapBufferObjectFailed", "mapping of buffer object failed"},
  {206, "cudaErrorUnmapBufferObjectFailed", "unmapping of buffer object failed"},
  {207, "cudaErrorArrayIsMapped", "array is mapped"},
  {208, "cudaErrorAlreadyMapped", "resource already mapped"},
  {209, "cudaErrorNoKernelImageForDevice", "no kernel image is available for execution on the device"},
  {210, "cudaErrorAlreadyAcquired", "resource already acquired"},
  {211, "cudaErrorNotMapped", "resource not mapped"},
  {212, "cudaErrorNotMappedAsArray", "resource not mapped as array"},
  {213, "cudaErrorNotMappedAsPointer", "resource not mapped as pointer"},
  {214, "cudaErrorECCUncorrectable", "uncorrectable ECC error encountered"},
  {215, "cudaErrorUnsupportedLimit", "limit is not supported on this architecture"},
  {216, "cudaErrorDeviceAlreadyInUse", "exclusive-thread device already in use by a different thread"},
  {217, "cudaErrorPeerAccessUnsupported", "peer access is not supported between these two devices"},
  {218, "cudaErrorInvalidPtx", "a PTX JIT compilation failed"},
  {219, "cudaErrorInvalidGraphicsContext", "invalid OpenGL or DirectX context"},
  {220, "cudaErrorNvlinkUncorrectable", "uncorrectable NVLink error detected during the execution"},
  {221, "cudaErrorJitCompilerNotFound", "PTX JIT compiler library not found"},
  {222, "cudaErrorUnsupportedPtxVersion", "the provided PTX was compiled with an unsupported toolchain."},
  {223, "cudaErrorJitCompilationDisabled", "PTX JIT compilation was disabled"},
  {224, "cudaErrorUnsupportedExecAffinity", "the provided execution affinity is not supported"},
  {225, "cudaErrorUnsupportedDevSideSync", "the provided PTX contains unsupported call to cudaDeviceSynchronize"},
  {226, "cudaErrorContained", "Invalid access of peer GPU memory over nvlink or a hardware error"},
  {227, "cudaErrorInsufficientLoaderVersion", "Loader version is insufficient for fatbin"},
  {300, "cudaErrorInvalidSource", "device kernel image is invalid"},
  {301, "cudaErrorFileNotFound", "file not found"},
  {302, "cudaErrorSharedObjectSymbolNotFound", "shared object symbol not found"},
  {303, "cudaErrorSharedObjectInitFailed", "shared object initialization failed"},
  {304, "cudaErrorOperatingSystem", "OS call failed or operation not supported on this OS"},
  {400, "cudaErrorInvalidResourceHandle", "invalid resource handle"},
  {401, "cudaErrorIllegalState", "the operation cannot be performed in the present state"},
  {402, "cudaErrorLossyQuery", "attempted introspection would be semantically lossy"},
  {500, "cudaErrorSymbolNotFound", "named symbol not found"},
  {600, "cudaErrorNotReady", "device not ready"},
  {700, "cudaErrorIllegalAddress", "an illegal memory access was encountered"},
  {701, "cudaErrorLaunchOutOfResources", "too many resources requested for launch"},
  {702, "cudaErrorLaunchTimeout", "the launch timed out and was terminated"},
  {703, "cudaErrorLaunchIncompatibleTexturing", "launch uses incompatible texturing mode"},
  {704, "cudaErrorPeerAccessAlreadyEnabled", "peer access is already enabled"},
  {705, "cudaErrorPeerAccessNotEnabled", "peer access has not been enabled"},
  {708, "cudaErrorSetOnActiveProcess", "cannot set while device is active in this process"},
  {709, "cudaErrorContextIsDestroyed", "context is destroyed"},
  {710, "cudaErrorAssert", "device-side assert triggered"},
  {711, "cudaErrorTooManyPeers", "peer mapping resources exhausted"},
  {712, "cudaErrorHostMemoryAlreadyRegistered", "part or all of the requested memory range is already mapped"},
  {713, "cudaErrorHostMemoryNotRegistered", "pointer does not correspond to a registered memory region"},
  {714, "cudaErrorHardwareStackError", "hardware stack error"},
  {715, "cudaErrorIllegalInstruction", "an illegal instruction was encountered"},
  {716, "cudaErrorMisalignedAddress", "misaligned address"},
  {717, "cudaErrorInvalidAddressSpace", "operation not supported on global/shared address space"},
  {718, "cudaErrorInvalidPc", "invalid program counter"},
  {719, "cudaErrorLaunchFailure", "unspecified launch failure"},
  {720, "cudaErrorCooperativeLaunchTooLarge", "too many blocks in cooperative launch"},
  {721, "cudaErrorTensorMemoryLeak", "tensor memory not completely freed"},
  {800, "cudaErrorNotPermitted", "operation not permitted"},
  {801, "cudaErrorNotSupported", "operation not supported"},
  {802, "cudaErrorSystemNotReady", "system not yet initialized"},
  {803, "cudaErrorSystemDriverMismatch", "system has unsupported display driver / cuda driver combination"},
  {804, "cudaErrorCompatNotSupportedOnDevice", "forward compatibility was attempted on non supported HW"},
  {805, "cudaErrorMpsConnectionFailed", "MPS client failed to connect to the MPS control daemon or the MPS server"},
  {806, "cudaErrorMpsRpcFailure", "the remote procedural call between the MPS server and the MPS client failed"},
  {807, "cudaErrorMpsServerNotReady", "MPS server is not ready to accept new MPS client requests"},
  {808, "cudaErrorMpsMaxClientsReached", "the hardware resources required to create MPS client have been exhausted"},
  {809, "cudaErrorMpsMaxConnectionsReached", "the hardware resources required to support device connections have been exhausted"},
  {810, "cudaErrorMpsClientTerminated", "the MPS client has been terminated by the server"},
  {811, "cudaErrorCdpNotSupported", "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"},
  {812, "cudaErrorCdpVersionMismatch", "unsupported interaction between different versions of CUDA Dynamic Parallelism"},
  {900, "cudaErrorStreamCaptureUnsupported", "operation not permitted when stream is capturing"},
  {901, "cudaErrorStreamCaptureInvalidated", "operation failed due to a previous error during capture"},
  {902, "cudaErrorStreamCaptureMerge", "operation would result in a merge of separate capture sequences"},
  {903, "cudaErrorStreamCaptureUnmatched", "capture was not ended in the same stream as it began"},
  {904, "cudaErrorStreamCaptureUnjoined", "capturing stream has unjoined work"},
  {905, "cudaErrorStreamCaptureIsolation", "dependency created on uncaptured work in another stream"},
  {906, "cudaErrorStreamCaptureImplicit", "operation would make the legacy stream depend on a capturing blocking stream"},
  {907, "cudaErrorCapturedEvent", "operation not permitted on an event last recorded in a capturing stream"},
  {908, "cudaErrorStreamCaptureWrongThread", "attempt to terminate a thread-local capture sequence from another thread"},
  {909, "cudaErrorTimeout", "wait operation timed out"},
  {910, "cudaErrorGraphExecUpdateFailure", "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"},
  {911, "cudaErrorExternalDevice", "an async error has occured in external entity outside of CUDA"},
  {912, "cudaErrorInvalidClusterSize", "a kernel launch error has occurred due to cluster misconfiguration"},
  {913, "cudaErrorFunctionNotLoaded", "the function handle is not loaded when calling an API that requires a loaded function"},
  {914, "cudaErrorInvalidResourceType", "one or more resources passed in are not valid resource types for the operation"},
  {915, "cudaErrorInvalidResourceConfiguration", "one or more resources are insufficient or non-applicable for the operation"},
  {917, "cudaErrorStreamDetached", "API call not permitted since the green context associated with the stream has been destroyed"},
  {918, "cudaErrorGraphRecaptureFailure", "recapturing to the source graph failed and had to be terminated"},
  {919, "cudaErrorFabricNotReady", "GPU fabric is not ready within the probe wait budget; application may retry (see CUDA_FABRIC_INIT_TIMEOUT_MS)"},
  {999, "cudaErrorUnknown", "unknown error"},
  {10000, "cudaErrorApiFailureBase", "api failure base"},
};

static const ErrorEntry kCuErrors[] = {
  {0, "CUDA_SUCCESS", "no error"},
  {1, "CUDA_ERROR_INVALID_VALUE", "invalid argument"},
  {2, "CUDA_ERROR_OUT_OF_MEMORY", "out of memory"},
  {3, "CUDA_ERROR_NOT_INITIALIZED", "initialization error"},
  {4, "CUDA_ERROR_DEINITIALIZED", "driver shutting down"},
  {5, "CUDA_ERROR_PROFILER_DISABLED", "profiler disabled while using external profiling tool"},
  {6, "CUDA_ERROR_PROFILER_NOT_INITIALIZED", "profiler not initialized: call cudaProfilerInitialize()"},
  {7, "CUDA_ERROR_PROFILER_ALREADY_STARTED", "profiler already started"},
  {8, "CUDA_ERROR_PROFILER_ALREADY_STOPPED", "profiler already stopped"},
  {34, "CUDA_ERROR_STUB_LIBRARY", "CUDA driver is a stub library"},
  {36, "CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER", "API call is not supported in the installed CUDA driver"},
  {46, "CUDA_ERROR_DEVICE_UNAVAILABLE", "CUDA-capable device(s) is/are busy or unavailable"},
  {100, "CUDA_ERROR_NO_DEVICE", "no CUDA-capable device is detected"},
  {101, "CUDA_ERROR_INVALID_DEVICE", "invalid device ordinal"},
  {102, "CUDA_ERROR_DEVICE_NOT_LICENSED", "device doesn't have valid Grid license"},
  {200, "CUDA_ERROR_INVALID_IMAGE", "device kernel image is invalid"},
  {201, "CUDA_ERROR_INVALID_CONTEXT", "invalid device context"},
  {202, "CUDA_ERROR_CONTEXT_ALREADY_CURRENT", "context already current"},
  {205, "CUDA_ERROR_MAP_FAILED", "mapping of buffer object failed"},
  {206, "CUDA_ERROR_UNMAP_FAILED", "unmapping of buffer object failed"},
  {207, "CUDA_ERROR_ARRAY_IS_MAPPED", "array is mapped"},
  {208, "CUDA_ERROR_ALREADY_MAPPED", "resource already mapped"},
  {209, "CUDA_ERROR_NO_BINARY_FOR_GPU", "no kernel image is available for execution on the device"},
  {210, "CUDA_ERROR_ALREADY_ACQUIRED", "resource already acquired"},
  {211, "CUDA_ERROR_NOT_MAPPED", "resource not mapped"},
  {212, "CUDA_ERROR_NOT_MAPPED_AS_ARRAY", "resource not mapped as array"},
  {213, "CUDA_ERROR_NOT_MAPPED_AS_POINTER", "resource not mapped as pointer"},
  {214, "CUDA_ERROR_ECC_UNCORRECTABLE", "uncorrectable ECC error encountered"},
  {215, "CUDA_ERROR_UNSUPPORTED_LIMIT", "limit is not supported on this architecture"},
  {216, "CUDA_ERROR_CONTEXT_ALREADY_IN_USE", "exclusive-thread device already in use by a different thread"},
  {217, "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED", "peer access is not supported between these two devices"},
  {218, "CUDA_ERROR_INVALID_PTX", "a PTX JIT compilation failed"},
  {219, "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT", "invalid OpenGL or DirectX context"},
  {220, "CUDA_ERROR_NVLINK_UNCORRECTABLE", "uncorrectable NVLink error detected during the execution"},
  {221, "CUDA_ERROR_JIT_COMPILER_NOT_FOUND", "PTX JIT compiler library not found"},
  {222, "CUDA_ERROR_UNSUPPORTED_PTX_VERSION", "the provided PTX was compiled with an unsupported toolchain."},
  {223, "CUDA_ERROR_JIT_COMPILATION_DISABLED", "PTX JIT compilation was disabled"},
  {224, "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY", "the provided execution affinity is not supported"},
  {225, "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC", "the provided PTX contains unsupported call to cudaDeviceSynchronize"},
  {226, "CUDA_ERROR_CONTAINED", "Invalid access of peer GPU memory over nvlink or a hardware error"},
  {300, "CUDA_ERROR_INVALID_SOURCE", "device kernel image is invalid"},
  {301, "CUDA_ERROR_FILE_NOT_FOUND", "file not found"},
  {302, "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND", "shared object symbol not found"},
  {303, "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED", "shared object initialization failed"},
  {304, "CUDA_ERROR_OPERATING_SYSTEM", "OS call failed or operation not supported on this OS"},
  {400, "CUDA_ERROR_INVALID_HANDLE", "invalid resource handle"},
  {401, "CUDA_ERROR_ILLEGAL_STATE", "the operation cannot be performed in the present state"},
  {402, "CUDA_ERROR_LOSSY_QUERY", "attempted introspection would be semantically lossy"},
  {500, "CUDA_ERROR_NOT_FOUND", "named symbol not found"},
  {600, "CUDA_ERROR_NOT_READY", "device not ready"},
  {700, "CUDA_ERROR_ILLEGAL_ADDRESS", "an illegal memory access was encountered"},
  {701, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES", "too many resources requested for launch"},
  {702, "CUDA_ERROR_LAUNCH_TIMEOUT", "the launch timed out and was terminated"},
  {703, "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING", "launch uses incompatible texturing mode"},
  {704, "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED", "peer access is already enabled"},
  {705, "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED", "peer access has not been enabled"},
  {708, "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE", "cannot set while device is active in this process"},
  {709, "CUDA_ERROR_CONTEXT_IS_DESTROYED", "context is destroyed"},
  {710, "CUDA_ERROR_ASSERT", "device-side assert triggered"},
  {711, "CUDA_ERROR_TOO_MANY_PEERS", "peer mapping resources exhausted"},
  {712, "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED", "part or all of the requested memory range is already mapped"},
  {713, "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED", "pointer does not correspond to a registered memory region"},
  {714, "CUDA_ERROR_HARDWARE_STACK_ERROR", "hardware stack error"},
  {715, "CUDA_ERROR_ILLEGAL_INSTRUCTION", "an illegal instruction was encountered"},
  {716, "CUDA_ERROR_MISALIGNED_ADDRESS", "misaligned address"},
  {717, "CUDA_ERROR_INVALID_ADDRESS_SPACE", "operation not supported on global/shared address space"},
  {718, "CUDA_ERROR_INVALID_PC", "invalid program counter"},
  {719, "CUDA_ERROR_LAUNCH_FAILED", "unspecified launch failure"},
  {720, "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE", "too many blocks in cooperative launch"},
  {721, "CUDA_ERROR_TENSOR_MEMORY_LEAK", "tensor memory not completely freed"},
  {800, "CUDA_ERROR_NOT_PERMITTED", "operation not permitted"},
  {801, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"},
  {802, "CUDA_ERROR_SYSTEM_NOT_READY", "system not yet initialized"},
  {803, "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH", "system has unsupported display driver / cuda driver combination"},
  {804, "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE", "forward compatibility was attempted on non supported HW"},
  {805, "CUDA_ERROR_MPS_CONNECTION_FAILED", "MPS client failed to connect to the MPS control daemon or the MPS server"},
  {806, "CUDA_ERROR_MPS_RPC_FAILURE", "the remote procedural call between the MPS server and the MPS client failed"},
  {807, "CUDA_ERROR_MPS_SERVER_NOT_READY", "MPS server is not ready to accept new MPS client requests"},
  {808, "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED", "the hardware resources required to create MPS client have been exhausted"},
  {809, "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED", "the hardware resources required to support device connections have been exhausted"},
  {810, "CUDA_ERROR_MPS_CLIENT_TERMINATED", "the MPS client has been terminated by the server"},
  {811, "CUDA_ERROR_CDP_NOT_SUPPORTED", "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"},
  {812, "CUDA_ERROR_CDP_VERSION_MISMATCH", "unsupported interaction between different versions of CUDA Dynamic Parallelism"},
  {900, "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED", "operation not permitted when stream is capturing"},
  {901, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED", "operation failed due to a previous error during capture"},
  {902, "CUDA_ERROR_STREAM_CAPTURE_MERGE", "operation would result in a merge of separate capture sequences"},
  {903, "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED", "capture was not ended in the same stream as it began"},
  {904, "CUDA_ERROR_STREAM_CAPTURE_UNJOINED", "capturing stream has unjoined work"},
  {905, "CUDA_ERROR_STREAM_CAPTURE_ISOLATION", "dependency created on uncaptured work in another stream"},
  {906, "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT", "operation would make the legacy stream depend on a capturing blocking stream"},
  {907, "CUDA_ERROR_CAPTURED_EVENT", "operation not permitted on an event last recorded in a capturing stream"},
  {908, "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD", "attempt to terminate a thread-local capture sequence from another thread"},
  {909, "CUDA_ERROR_TIMEOUT", "wait operation timed out"},
  {910, "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE", "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"},
  {911, "CUDA_ERROR_EXTERNAL_DEVICE", "an async error has occured in external entity outside of CUDA"},
  {912, "CUDA_ERROR_INVALID_CLUSTER_SIZE", "a kernel launch error has occurred due to cluster misconfiguration"},
  {913, "CUDA_ERROR_FUNCTION_NOT_LOADED", "the function handle is not loaded when calling an API that requires a loaded function"},
  {914, "CUDA_ERROR_INVALID_RESOURCE_TYPE", "one or more resources passed in are not valid resource types for the operation"},
  {915, "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION", "one or more resources are insufficient or non-applicable for the operation"},
  {916, "CUDA_ERROR_KEY_ROTATION", "an error happened during the key rotation sequence"},
  {999, "CUDA_ERROR_UNKNOWN", "unknown error"},
};

struct AttrEntry {
  int code;
  int value;
};

static const AttrEntry kGb10Attrs[] = {
  {1, 1024},
  {2, 1024},
  {3, 1024},
  {4, 64},
  {5, 2147483647},
  {6, 65535},
  {7, 65535},
  {8, 49152},
  {9, 65536},
  {10, 32},
  {11, 2147483647},
  {12, 65536},
  {13, 2418000},
  {14, 512},
  {15, 1},
  {16, 48},
  {17, 1},
  {18, 1},
  {19, 1},
  {20, 0},
  {21, 131072},
  {22, 131072},
  {23, 65536},
  {24, 16384},
  {25, 16384},
  {26, 16384},
  {27, 32768},
  {28, 32768},
  {29, 2048},
  {30, 512},
  {31, 1},
  {32, 0},
  {33, 1},
  {34, 0},
  {35, 0},
  {36, 8533000},
  {37, 256},
  {38, 25165824},
  {39, 1536},
  {40, 1},
  {41, 1},
  {42, 32768},
  {43, 2048},
  {44, 1},
  {45, 32768},
  {46, 32768},
  {47, 8192},
  {48, 8192},
  {49, 32768},
  {50, 15},
  {51, 32},
  {52, 32768},
  {53, 32768},
  {54, 2046},
  {55, 32768},
  {56, 131072},
  {57, 65536},
  {58, 16384},
  {59, 16384},
  {60, 16384},
  {61, 32768},
  {62, 2048},
  {63, 32768},
  {64, 32768},
  {65, 2048},
  {66, 32768},
  {67, 32768},
  {68, 2046},
  {69, 268435456},
  {70, 131072},
  {71, 65000},
  {72, 2097120},
  {73, 32768},
  {74, 32768},
  {75, 12},
  {76, 1},
  {77, 32768},
  {78, 1},
  {79, 1},
  {80, 1},
  {81, 102400},
  {82, 65536},
  {83, 1},
  {84, 0},
  {85, 0},
  {86, 1},
  {87, 64},
  {88, 1},
  {89, 1},
  {90, 1},
  {91, 1},
  {92, 0},
  {93, 0},
  {94, 0},
  {95, 1},
  {96, 1},
  {97, 101376},
  {98, 0},
  {99, 1},
  {100, 1},
  {101, 0},
  {102, 1},
  {103, 1},
  {104, 0},
  {105, 0},
  {106, 24},
  {107, 1},
  {108, 18874368},
  {109, 134217728},
  {110, 0},
  {111, 1024},
  {112, 1},
  {113, 0},
  {114, 1},
  {115, 1},
  {116, 0},
  {117, 1},
  {118, 100},
  {119, 1},
  {120, 1},
  {121, 1},
  {122, 1},
  {123, 1},
  {124, 0},
  {125, 1},
  {126, 4},
  {127, 1},
  {128, 0},
  {129, 1},
  {130, 0},
  {131, -1},
  {132, 0},
  {133, 0},
  {134, 0},
  {135, 0},
  {136, 0},
  {137, 0},
  {138, 0},
  {139, 772935902},
  {140, 4318},
  {141, 1},
  {142, 1},
  {143, 0},
  {144, 1},
  {145, 1},
  {146, 1},
  {147, 0},
};

constexpr int kDeviceCount = 1;
constexpr int kRuntimeVersion = 13050;
constexpr int kDriverVersion = 13000;
constexpr int kLeastStreamPriority = 0;
constexpr int kGreatestStreamPriority = -5;
constexpr size_t kPitchAlignment = 512u;
constexpr size_t kDeviceAllocAlignment = 256u;
constexpr size_t kHostAllocAlignment = 4096u;
constexpr uint64_t kDeviceTotalMem = 130594021376ull;
constexpr unsigned int kCtxApiVersion = 3020u;
constexpr const char* kDeviceName = "NVIDIA GB10";
constexpr const char* kDevicePciBusId = "000F:01:00.0";
constexpr unsigned char kDeviceUuidBytes[16] = {
    0x47, 0x42, 0x31, 0x30, 0x2d, 0x45, 0x4d, 0x55,
    0x00, 0x01, 0x12, 0x10, 0x13, 0x50, 0x00, 0x01
};

constexpr uintptr_t kPrimaryCtxHandle = 0x30000u;

enum class AllocKind {
  Device,
  Managed,
  HostPinned,
};

struct AllocRecord {
  void* ptr = nullptr;
  size_t size = 0;
  AllocKind kind = AllocKind::Device;
  int device = 0;
  unsigned int flags = 0;
  unsigned int sync_memops = 0;
  uint64_t buffer_id = 0;
  CUcontext ctx = nullptr;
};

struct HostRegRecord {
  void* ptr = nullptr;
  size_t size = 0;
  unsigned int flags = 0;
  unsigned int sync_memops = 0;
};

struct StreamRecord {
  uint64_t id = 0;
  unsigned int flags = 0;
  int priority = 0;
  int device = 0;
  CUcontext ctx = nullptr;
};

struct EventRecord {
  unsigned int flags = 0;
  bool recorded = false;
  int64_t timestamp_ns = 0;
  int device = 0;
  CUcontext ctx = nullptr;
};

struct ContextRecord {
  CUdevice dev = 0;
  unsigned int flags = 0;
  bool is_primary = false;
  cudaFuncCache cache_cfg = cudaFuncCachePreferNone;
  cudaSharedMemConfig smem_cfg = cudaSharedMemBankSizeFourByte;
  size_t limits[11] = {};
};

struct ThreadState {
  cudaError_t last_error = cudaSuccess;
  int current_device = 0;
  std::vector<CUcontext> ctx_stack;
  bool in_callback = false;
};

static thread_local ThreadState g_tls;

static void init_default_limits(size_t limits[11]) {
  for (int i = 0; i < 11; ++i) limits[i] = 0;
  limits[cudaLimitStackSize] = 1024u;
  limits[cudaLimitPrintfFifoSize] = 2359296u;
  limits[cudaLimitMallocHeapSize] = 8388608u;
  limits[cudaLimitDevRuntimePendingLaunchCount] = 2048u;
  limits[cudaLimitMaxL2FetchGranularity] = 64u;
  limits[cudaLimitPersistingL2CacheSize] = 4718592u;
}

struct RuntimeState {
  std::mutex mu;
  bool driver_initialized = false;
  bool primary_active = false;
  unsigned int primary_refcount = 0;
  unsigned int primary_flags = 0u;
  uint64_t next_stream_handle = 0x10000u;
  uint64_t next_event_handle = 0x20000u;
  uint64_t next_ctx_handle = 0x30008u;
  uint64_t next_stream_id = 10u;
  uint64_t next_buffer_id = 1u;
  size_t allocated_bytes = 0;

  std::map<CUcontext, ContextRecord> contexts;
  std::map<uintptr_t, AllocRecord> allocs;
  std::map<uintptr_t, HostRegRecord> host_regs;
  std::map<CUstream, StreamRecord> streams;
  std::map<CUevent, EventRecord> events;

  CUcontext primary_ctx_handle() const { return reinterpret_cast<CUcontext>(kPrimaryCtxHandle); }

  ContextRecord& ensure_primary_locked() {
    const CUcontext h = primary_ctx_handle();
    auto it = contexts.find(h);
    if (it == contexts.end()) {
      ContextRecord rec;
      rec.dev = 0;
      rec.flags = primary_flags;
      rec.is_primary = true;
      init_default_limits(rec.limits);
      it = contexts.emplace(h, rec).first;
    }
    primary_active = true;
    return it->second;
  }

  ContextRecord* current_ctx_locked() {
    if (!g_tls.ctx_stack.empty()) {
      auto it = contexts.find(g_tls.ctx_stack.back());
      if (it != contexts.end()) return &it->second;
    }
    return nullptr;
  }

  ContextRecord& ensure_rt_ctx_locked() {
    driver_initialized = true;
    ContextRecord& p = ensure_primary_locked();
    if (g_tls.ctx_stack.empty()) {
      g_tls.ctx_stack.push_back(primary_ctx_handle());
    } else if (contexts.find(g_tls.ctx_stack.back()) == contexts.end()) {
      g_tls.ctx_stack.back() = primary_ctx_handle();
    }
    ContextRecord* cur = current_ctx_locked();
    return cur ? *cur : p;
  }

  const AllocRecord* find_alloc_locked(uintptr_t addr) const {
    if (addr == 0 || allocs.empty()) return nullptr;
    auto it = allocs.upper_bound(addr);
    if (it == allocs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  AllocRecord* find_alloc_mut_locked(uintptr_t addr) {
    if (addr == 0 || allocs.empty()) return nullptr;
    auto it = allocs.upper_bound(addr);
    if (it == allocs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  const HostRegRecord* find_host_reg_locked(uintptr_t addr) const {
    if (addr == 0 || host_regs.empty()) return nullptr;
    auto it = host_regs.upper_bound(addr);
    if (it == host_regs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  HostRegRecord* find_host_reg_mut_locked(uintptr_t addr) {
    if (addr == 0 || host_regs.empty()) return nullptr;
    auto it = host_regs.upper_bound(addr);
    if (it == host_regs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  bool host_reg_overlaps_locked(uintptr_t start, size_t size) const {
    if (host_regs.empty() || size == 0) return false;
    const uintptr_t end = start + size;
    auto it = host_regs.lower_bound(start);
    if (it != host_regs.end() && it->first < end) return true;
    if (it != host_regs.begin()) {
      --it;
      if (it->first + it->second.size > start) return true;
    }
    return false;
  }

  bool is_builtin_stream(CUstream s) const {
    return s == nullptr || s == CU_STREAM_LEGACY || s == CU_STREAM_PER_THREAD;
  }

  bool valid_stream_locked(CUstream s) const {
    if (is_builtin_stream(s)) return true;
    return streams.find(s) != streams.end();
  }

  void free_device_resources_locked() {
    for (auto it = allocs.begin(); it != allocs.end();) {
      if (it->second.kind != AllocKind::HostPinned) {
        if (allocated_bytes >= it->second.size) allocated_bytes -= it->second.size;
        free(it->second.ptr);
        it = allocs.erase(it);
      } else {
        ++it;
      }
    }
    streams.clear();
    events.clear();
    contexts.erase(primary_ctx_handle());
    primary_active = false;
    primary_refcount = 0;
    primary_flags = 0u;
  }

  void reset_everything_locked() {
    for (auto& kv : allocs) free(kv.second.ptr);
    allocs.clear();
    host_regs.clear();
    streams.clear();
    events.clear();
    contexts.clear();
    allocated_bytes = 0;
    driver_initialized = false;
    primary_active = false;
    primary_refcount = 0;
    primary_flags = 0u;
  }
};

static RuntimeState& state() {
  static RuntimeState s;
  return s;
}

static int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static cudaError_t rt_ret(cudaError_t err) {
  if (err != cudaSuccess) g_tls.last_error = err;
  return err;
}

static int clamp_priority(int p) {
  if (p < kGreatestStreamPriority) return kGreatestStreamPriority;
  if (p > kLeastStreamPriority) return kLeastStreamPriority;
  return p;
}

static size_t align_up(size_t n, size_t a) {
  return n == 0 ? 0 : ((n + a - 1u) / a) * a;
}

static void* alloc_aligned(size_t alignment, size_t bytes) {
  const size_t actual = bytes == 0 ? 1u : bytes;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, actual) != 0) return nullptr;
  return ptr;
}

static bool valid_memcpy_kind(enum cudaMemcpyKind kind) {
  return kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice ||
         kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice ||
         kind == cudaMemcpyDefault;
}

static bool range_within_tracked_locked(const RuntimeState& s, uintptr_t addr, size_t bytes) {
  if (bytes == 0) return true;
  if (addr + bytes < addr) return false;
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(rec->ptr);
    return (addr - base) + bytes <= rec->size;
  }
  if (const HostRegRecord* reg = s.find_host_reg_locked(addr)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(reg->ptr);
    return (addr - base) + bytes <= reg->size;
  }
  return true;
}

static cudaError_t do_alloc_locked(RuntimeState& s, void** out, size_t size, AllocKind kind, unsigned int flags, CUcontext ctx) {
  if (!out) return cudaErrorInvalidValue;
  if (size == 0) {
    *out = nullptr;
    return cudaSuccess;
  }
  if (size > kDeviceTotalMem) return cudaErrorMemoryAllocation;
  const size_t alignment = (kind == AllocKind::HostPinned) ? kHostAllocAlignment : kDeviceAllocAlignment;
  void* p = alloc_aligned(alignment, size);
  if (!p) return cudaErrorMemoryAllocation;
  AllocRecord rec;
  rec.ptr = p;
  rec.size = size;
  rec.kind = kind;
  rec.device = g_tls.current_device;
  rec.flags = flags;
  rec.buffer_id = s.next_buffer_id++;
  rec.ctx = ctx;
  s.allocs.emplace(reinterpret_cast<uintptr_t>(p), rec);
  s.allocated_bytes += size;
  *out = p;
  return cudaSuccess;
}

static cudaError_t do_free_locked(RuntimeState& s, void* ptr, bool host_only) {
  if (!ptr) return cudaSuccess;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  auto it = s.allocs.find(addr);
  if (it == s.allocs.end()) return cudaErrorInvalidValue;
  const bool is_host = (it->second.kind == AllocKind::HostPinned);
  if (host_only != is_host) return cudaErrorInvalidValue;
  if (s.allocated_bytes >= it->second.size) s.allocated_bytes -= it->second.size;
  free(it->second.ptr);
  s.allocs.erase(it);
  return cudaSuccess;
}

static cudaError_t do_memcpy_1d_locked(const RuntimeState& s, void* dst, const void* src, size_t count) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return cudaErrorInvalidValue;
  if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), count) ||
      !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(src), count)) {
    return cudaErrorInvalidValue;
  }
  memmove(dst, src, count);
  return cudaSuccess;
}

static cudaError_t do_memcpy_2d_locked(const RuntimeState& s, void* dst, size_t dpitch, const void* src, size_t spitch,
                                       size_t width, size_t height, bool pitch_err_code) {
  if (width > dpitch || width > spitch) return pitch_err_code ? cudaErrorInvalidPitchValue : cudaErrorInvalidValue;
  if (width == 0 || height == 0) return cudaSuccess;
  if (!dst || !src) return cudaErrorInvalidValue;
  const size_t dspan = (height - 1u) * dpitch + width;
  const size_t sspan = (height - 1u) * spitch + width;
  if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), dspan) ||
      !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(src), sspan)) {
    return cudaErrorInvalidValue;
  }
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* q = static_cast<const uint8_t*>(src);
  for (size_t y = 0; y < height; ++y) {
    memmove(d + y * dpitch, q + y * spitch, width);
  }
  return cudaSuccess;
}

static cudaError_t do_memset_2d_locked(const RuntimeState& s, void* dst, size_t pitch, int value, size_t width, size_t height) {
  if (width > pitch) return cudaErrorInvalidValue;
  if (width == 0 || height == 0) return cudaSuccess;
  if (!dst) return cudaErrorInvalidValue;
  const size_t span = (height - 1u) * pitch + width;
  if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), span)) return cudaErrorInvalidValue;
  uint8_t* d = static_cast<uint8_t*>(dst);
  for (size_t y = 0; y < height; ++y) {
    memset(d + y * pitch, value & 0xFF, width);
  }
  return cudaSuccess;
}

static bool valid_limit_code(int limit) {
  return limit == cudaLimitStackSize || limit == cudaLimitPrintfFifoSize || limit == cudaLimitMallocHeapSize ||
         limit == cudaLimitDevRuntimePendingLaunchCount || limit == cudaLimitMaxL2FetchGranularity ||
         limit == cudaLimitPersistingL2CacheSize;
}

static cudaError_t get_limit_locked(const ContextRecord& ctx, int limit, size_t* out) {
  if (!out) return cudaErrorInvalidValue;
  if (limit == cudaLimitDevRuntimeSyncDepth) return cudaErrorUnsupportedLimit;
  if (!valid_limit_code(limit)) return cudaErrorInvalidValue;
  *out = ctx.limits[limit];
  return cudaSuccess;
}

static cudaError_t set_limit_locked(ContextRecord& ctx, int limit, size_t val) {
  if (limit == cudaLimitDevRuntimeSyncDepth) return cudaErrorUnsupportedLimit;
  if (!valid_limit_code(limit)) return cudaErrorInvalidValue;
  ctx.limits[limit] = val;
  return cudaSuccess;
}

static int lookup_gb10_attr(int attr, int* out) {
  for (size_t i = 0; i < sizeof(kGb10Attrs) / sizeof(kGb10Attrs[0]); ++i) {
    if (kGb10Attrs[i].code == attr) {
      *out = kGb10Attrs[i].value;
      return 0;
    }
  }
  return -1;
}

static bool pci_id_matches(const char* s) {
  if (!s) return false;
  /* Accept canonical "000F:01:00.0" case-insensitively and short form "0F:01:00.0" or "01:00.0". */
  auto eq_ci = [](const char* a, const char* b) {
    while (*a && *b) {
      char ca = (*a >= 'a' && *a <= 'z') ? char(*a - 32) : *a;
      char cb = (*b >= 'a' && *b <= 'z') ? char(*b - 32) : *b;
      if (ca != cb) return false;
      ++a; ++b;
    }
    return *a == 0 && *b == 0;
  };
  return eq_ci(s, kDevicePciBusId) || eq_ci(s, "0000:01:00.0") || eq_ci(s, "01:00.0");
}

struct CallbackGuard {
  bool prev;
  CallbackGuard() : prev(g_tls.in_callback) { g_tls.in_callback = true; }
  ~CallbackGuard() { g_tls.in_callback = prev; }
};

static CUresult rt_to_cu(cudaError_t e) { return static_cast<CUresult>(static_cast<int>(e)); }

static bool cu_require_init_and_ctx(RuntimeState& s, ContextRecord** out_ctx, CUresult* out_err) {
  if (g_tls.in_callback) {
    *out_err = CUDA_ERROR_NOT_PERMITTED;
    return false;
  }
  if (!s.driver_initialized) {
    *out_err = CUDA_ERROR_NOT_INITIALIZED;
    return false;
  }
  ContextRecord* ctx = s.current_ctx_locked();
  if (!ctx) {
    *out_err = CUDA_ERROR_INVALID_CONTEXT;
    return false;
  }
  *out_ctx = ctx;
  return true;
}

static const void* cu_src_ptr(CUmemorytype mt, const void* host, CUdeviceptr dev, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
  const uint8_t* base = (mt == CU_MEMORYTYPE_HOST) ? static_cast<const uint8_t*>(host)
                                                   : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(dev));
  if (!base) return nullptr;
  return base + z * height * pitch + y * pitch + x;
}

static void* cu_dst_ptr(CUmemorytype mt, void* host, CUdeviceptr dev, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
  uint8_t* base = (mt == CU_MEMORYTYPE_HOST) ? static_cast<uint8_t*>(host)
                                             : reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dev));
  if (!base) return nullptr;
  return base + z * height * pitch + y * pitch + x;
}

}  // namespace

/* ============================================================================================
 * Internal emu::rt interface (shared with Lane 13: Emu Runtime Launch & Devices)
 * ============================================================================================ */

namespace emu {
namespace rt {

cudaError_t record_error(cudaError_t err) { return rt_ret(err); }
cudaError_t peek_last_error() { return g_tls.last_error; }
cudaError_t take_last_error() {
  const cudaError_t e = g_tls.last_error;
  g_tls.last_error = cudaSuccess;
  return e;
}
void set_last_error(cudaError_t err) { g_tls.last_error = err; }

cudaError_t ensure_initialized() {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

int current_device() { return g_tls.current_device; }

cudaError_t validate_stream(cudaStream_t stream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return s.valid_stream_locked(stream) ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

cudaError_t device_attribute(int device, int attr, int* value) {
  if (!value) return cudaErrorInvalidValue;
  if (device < 0 || device >= kDeviceCount) return cudaErrorInvalidDevice;
  return lookup_gb10_attr(attr, value) == 0 ? cudaSuccess : cudaErrorInvalidValue;
}

const char* device_name(int device) { return (device >= 0 && device < kDeviceCount) ? kDeviceName : nullptr; }
size_t device_total_mem(int device) { return (device >= 0 && device < kDeviceCount) ? kDeviceTotalMem : 0u; }
const char* device_pci_bus_id(int device) { return (device >= 0 && device < kDeviceCount) ? kDevicePciBusId : nullptr; }
bool in_host_callback() { return g_tls.in_callback; }

void reset_all_for_test() {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.reset_everything_locked();
  g_tls.last_error = cudaSuccess;
  g_tls.current_device = 0;
  g_tls.ctx_stack.clear();
  g_tls.in_callback = false;
}

}  // namespace rt
}  // namespace emu

/* ============================================================================================
 * CUDA Runtime API core (cuda_runtime_api.h)
 * ============================================================================================ */

extern "C" {

const char* CUDARTAPI cudaGetErrorName(cudaError_t error) {
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kRtErrors) / sizeof(kRtErrors[0]); ++i) {
    if (kRtErrors[i].code == code) return kRtErrors[i].name;
  }
  return "unrecognized error code";
}

const char* CUDARTAPI cudaGetErrorString(cudaError_t error) {
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kRtErrors) / sizeof(kRtErrors[0]); ++i) {
    if (kRtErrors[i].code == code) return kRtErrors[i].desc;
  }
  return "unrecognized error code";
}

cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) {
  if (!count) return rt_ret(cudaErrorInvalidValue);
  *count = kDeviceCount;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  *device = g_tls.current_device;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDevice(int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  g_tls.current_device = device;
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != 0 || (deviceFlags & ~cudaDeviceMask) != 0) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.primary_flags = deviceFlags;
  g_tls.current_device = device;
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  ctx.flags = deviceFlags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceReset(void) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const CUcontext pctx = s.primary_ctx_handle();
  s.free_device_resources_locked();
  for (auto it = g_tls.ctx_stack.begin(); it != g_tls.ctx_stack.end();) {
    if (*it == pctx) it = g_tls.ctx_stack.erase(it);
    else ++it;
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDeviceFlags(unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if ((flags & ~cudaDeviceMask) != 0) return rt_ret(cudaErrorInvalidValue);
  const unsigned int sched = flags & cudaDeviceScheduleMask;
  if (sched != 0 && sched != cudaDeviceScheduleSpin && sched != cudaDeviceScheduleYield && sched != cudaDeviceScheduleBlockingSync) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.primary_flags = flags;
  auto it = s.contexts.find(s.primary_ctx_handle());
  if (it != s.contexts.end()) it->second.flags = s.primary_flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDeviceFlags(unsigned int* flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!flags) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  *flags = ctx.flags | cudaDeviceMapHost;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (leastPriority) *leastPriority = kLeastStreamPriority;
  if (greatestPriority) *greatestPriority = kGreatestStreamPriority;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetLimit(size_t* pValue, enum cudaLimit limit) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  return rt_ret(get_limit_locked(ctx, static_cast<int>(limit), pValue));
}

cudaError_t CUDARTAPI cudaDeviceSetLimit(enum cudaLimit limit, size_t value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  return rt_ret(set_limit_locked(ctx, static_cast<int>(limit), value));
}

cudaError_t CUDARTAPI cudaDeviceGetCacheConfig(enum cudaFuncCache* pCacheConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pCacheConfig) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  *pCacheConfig = ctx.cache_cfg;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSetCacheConfig(enum cudaFuncCache cacheConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (cacheConfig < cudaFuncCachePreferNone || cacheConfig > cudaFuncCachePreferEqual) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  ctx.cache_cfg = cacheConfig;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetSharedMemConfig(enum cudaSharedMemConfig* pConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pConfig) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  *pConfig = ctx.smem_cfg;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSetSharedMemConfig(enum cudaSharedMemConfig config) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (config < cudaSharedMemBankSizeDefault || config > cudaSharedMemBankSizeEightByte) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  ctx.smem_cfg = (config == cudaSharedMemBankSizeDefault) ? cudaSharedMemBankSizeFourByte : config;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int* runtimeVersion) {
  if (!runtimeVersion) return rt_ret(cudaErrorInvalidValue);
  *runtimeVersion = kRuntimeVersion;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDriverGetVersion(int* driverVersion) {
  if (!driverVersion) return rt_ret(cudaErrorInvalidValue);
  *driverVersion = kDriverVersion;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
  if (!canAccessPeer) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount || peerDevice < 0 || peerDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  *canAccessPeer = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  if (!pciBusId || len <= 0) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  const size_t need = strlen(kDevicePciBusId) + 1u;
  if (static_cast<size_t>(len) < need) return rt_ret(cudaErrorInvalidValue);
  memcpy(pciBusId, kDevicePciBusId, need);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  if (!device || !pciBusId) return rt_ret(cudaErrorInvalidValue);
  if (!pci_id_matches(pciBusId)) return rt_ret(cudaErrorInvalidDevice);
  *device = 0;
  return cudaSuccess;
}

/* ---- Runtime Streams & Host Callbacks ----------------------------------------------------- */

cudaError_t CUDARTAPI cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pStream) return rt_ret(cudaErrorInvalidValue);
  if ((flags & ~cudaStreamNonBlocking) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUstream h = reinterpret_cast<CUstream>(static_cast<uintptr_t>(s.next_stream_handle));
  s.next_stream_handle += 8u;
  StreamRecord rec;
  rec.id = s.next_stream_id++;
  rec.flags = flags;
  rec.priority = clamp_priority(priority);
  rec.device = g_tls.current_device;
  rec.ctx = g_tls.ctx_stack.back();
  s.streams.emplace(h, rec);
  *pStream = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  return cudaStreamCreateWithPriority(pStream, flags, 0);
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithPriority(pStream, cudaStreamDefault, 0);
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.streams.find(stream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  s.streams.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaEventWaitDefault && flags != cudaEventWaitExternal) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!event || s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t hStream, unsigned int* flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!flags) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *flags = cudaStreamDefault;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *flags = it->second.flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t hStream, int* priority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!priority) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *priority = 0;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *priority = it->second.priority;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetId(cudaStream_t hStream, unsigned long long* streamId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!streamId) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (hStream == nullptr) {
    *streamId = 7ull;
    return cudaSuccess;
  }
  if (hStream == cudaStreamLegacy) {
    *streamId = 8ull;
    return cudaSuccess;
  }
  if (hStream == cudaStreamPerThread) {
    *streamId = 9ull;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *streamId = static_cast<unsigned long long>(it->second.id);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetDevice(cudaStream_t hStream, int* device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *device = g_tls.current_device;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *device = it->second.device;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!callback || flags != 0) return rt_ret(cudaErrorInvalidValue);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  CallbackGuard guard;
  callback(stream, cudaSuccess, userData);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!fn) return rt_ret(cudaErrorInvalidValue);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  CallbackGuard guard;
  fn(userData);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* pCaptureStatus) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pCaptureStatus) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  *pCaptureStatus = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

/* ---- Runtime Events ----------------------------------------------------------------------- */

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!event) return rt_ret(cudaErrorInvalidValue);
  const unsigned int valid_mask = cudaEventBlockingSync | cudaEventDisableTiming | cudaEventInterprocess;
  if ((flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  if ((flags & cudaEventInterprocess) != 0 && (flags & cudaEventDisableTiming) == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUevent h = reinterpret_cast<CUevent>(static_cast<uintptr_t>(s.next_event_handle));
  s.next_event_handle += 8u;
  EventRecord rec;
  rec.flags = flags;
  rec.recorded = false;
  rec.timestamp_ns = 0;
  rec.device = g_tls.current_device;
  rec.ctx = g_tls.ctx_stack.back();
  s.events.emplace(h, rec);
  *event = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!event) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.events.find(event);
  if (it == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  s.events.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaEventRecordDefault && flags != cudaEventRecordExternal) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!event) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.events.find(event);
  if (it == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  it->second.recorded = true;
  if ((it->second.flags & cudaEventDisableTiming) == 0) it->second.timestamp_ns = now_ns();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return cudaEventRecordWithFlags(event, stream, cudaEventRecordDefault);
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!event || s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!event || s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ms) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto is = start ? s.events.find(start) : s.events.end();
  auto ie = end ? s.events.find(end) : s.events.end();
  if (is == s.events.end() || ie == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!is->second.recorded || !ie->second.recorded) return rt_ret(cudaErrorInvalidResourceHandle);
  if (((is->second.flags | ie->second.flags) & cudaEventDisableTiming) != 0) {
    return rt_ret(cudaErrorInvalidResourceHandle);
  }
  *ms = static_cast<float>(static_cast<double>(ie->second.timestamp_ns - is->second.timestamp_ns) * 1e-6);
  return cudaSuccess;
}

/* ---- Runtime Memory Allocation, Copies, Memset, and Pointer Queries ----------------------- */

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Device, 0u, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_free_locked(s, devPtr, false));
}

cudaError_t CUDARTAPI cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const unsigned int valid_mask = cudaHostAllocPortable | cudaHostAllocMapped | cudaHostAllocWriteCombined;
  if ((flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, pHost, size, AllocKind::HostPinned, flags, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) {
  return cudaHostAlloc(ptr, size, cudaHostAllocDefault);
}

cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_free_locked(s, ptr, true));
}

cudaError_t CUDARTAPI cudaMallocManaged(void** devPtr, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Managed, flags, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || !pitch) return rt_ret(cudaErrorInvalidValue);
  if (width == 0 || height == 0) {
    *devPtr = nullptr;
    *pitch = 0u;
    return cudaSuccess;
  }
  const size_t p = align_up(width, kPitchAlignment);
  if (p < width || height > (SIZE_MAX / p)) return rt_ret(cudaErrorMemoryAllocation);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t err = do_alloc_locked(s, devPtr, p * height, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (err != cudaSuccess) return rt_ret(err);
  *pitch = p;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMalloc3D(struct cudaPitchedPtr* pitchedDevPtr, struct cudaExtent extent) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pitchedDevPtr) return rt_ret(cudaErrorInvalidValue);
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    pitchedDevPtr->ptr = nullptr;
    pitchedDevPtr->pitch = 0;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
    return cudaSuccess;
  }
  const size_t p = align_up(extent.width, kPitchAlignment);
  if (p < extent.width || extent.height > (SIZE_MAX / p) || extent.depth > (SIZE_MAX / (p * extent.height))) {
    return rt_ret(cudaErrorMemoryAllocation);
  }
  void* ptr = nullptr;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t err = do_alloc_locked(s, &ptr, p * extent.height * extent.depth, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (err != cudaSuccess) return rt_ret(err);
  pitchedDevPtr->ptr = ptr;
  pitchedDevPtr->pitch = p;
  pitchedDevPtr->xsize = extent.width;
  pitchedDevPtr->ysize = extent.height;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(hStream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Device, 0u, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(hStream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_free_locked(s, devPtr, false));
}

cudaError_t CUDARTAPI cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const unsigned int valid_mask = cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterIoMemory | cudaHostRegisterReadOnly;
  if (!ptr || size == 0 || (flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if (s.host_reg_overlaps_locked(addr, size)) return rt_ret(cudaErrorHostMemoryAlreadyRegistered);
  s.host_regs.emplace(addr, HostRegRecord{ptr, size, flags});
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostUnregister(void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ptr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.host_regs.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == s.host_regs.end()) return rt_ret(cudaErrorHostMemoryNotRegistered);
  s.host_regs.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pDevice || !pHost || flags != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(pHost);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned) {
      *pDevice = pHost;
      return cudaSuccess;
    }
  }
  if (s.find_host_reg_locked(addr) != nullptr) {
    *pDevice = pHost;
    return cudaSuccess;
  }
  return rt_ret(cudaErrorInvalidValue);
}

cudaError_t CUDARTAPI cudaHostGetFlags(unsigned int* pFlags, void* pHost) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pFlags || !pHost) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(pHost);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned) {
      *pFlags = rec->flags;
      return cudaSuccess;
    }
  }
  if (const HostRegRecord* reg = s.find_host_reg_locked(addr)) {
    *pFlags = reg->flags;
    return cudaSuccess;
  }
  return rt_ret(cudaErrorInvalidValue);
}

cudaError_t CUDARTAPI cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const size_t free_est = (kDeviceTotalMem > s.allocated_bytes) ? (kDeviceTotalMem - s.allocated_bytes) : 0u;
  if (free_bytes) *free_bytes = free_est;
  if (total_bytes) *total_bytes = kDeviceTotalMem;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaPointerGetAttributes(struct cudaPointerAttributes* attributes, const void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!attributes) return rt_ret(cudaErrorInvalidValue);
  memset(attributes, 0, sizeof(*attributes));
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!ptr) {
    attributes->type = cudaMemoryTypeUnregistered;
    attributes->device = -1;
    attributes->devicePointer = nullptr;
    attributes->hostPointer = nullptr;
    return cudaSuccess;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  void* mut = const_cast<void*>(ptr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    attributes->device = rec->device;
    if (rec->kind == AllocKind::Device) {
      attributes->type = cudaMemoryTypeDevice;
      attributes->devicePointer = mut;
      attributes->hostPointer = nullptr;
    } else if (rec->kind == AllocKind::Managed) {
      attributes->type = cudaMemoryTypeManaged;
      attributes->devicePointer = mut;
      attributes->hostPointer = mut;
    } else {
      attributes->type = cudaMemoryTypeHost;
      attributes->devicePointer = mut;
      attributes->hostPointer = mut;
    }
    return cudaSuccess;
  }
  if (s.find_host_reg_locked(addr) != nullptr) {
    attributes->type = cudaMemoryTypeHost;
    attributes->device = g_tls.current_device;
    attributes->devicePointer = mut;
    attributes->hostPointer = mut;
    return cudaSuccess;
  }
  /* GB10 UMA unregistered pageable pointer: type=Unregistered, device=-1, both pointers=ptr. */
  attributes->type = cudaMemoryTypeUnregistered;
  attributes->device = -1;
  attributes->devicePointer = mut;
  attributes->hostPointer = mut;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, width, height, true));
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, width, height, true));
}

static cudaError_t do_memcpy_3d_rt_locked(const RuntimeState& s, const struct cudaMemcpy3DParms* p) {
  if (!p) return cudaErrorInvalidValue;
  if (!valid_memcpy_kind(p->kind)) return cudaErrorInvalidMemcpyDirection;
  if (p->srcArray != nullptr || p->dstArray != nullptr) {
    fprintf(stderr, "cuda_emu: cudaMemcpy3D with cudaArray_t is not supported (owned by Texture/Surface lanes)\n");
    return cudaErrorNotSupported;
  }
  if (p->extent.width == 0 || p->extent.height == 0 || p->extent.depth == 0) return cudaSuccess;
  if (!p->srcPtr.ptr || !p->dstPtr.ptr) return cudaErrorInvalidValue;
  if (p->srcPos.x + p->extent.width > p->srcPtr.pitch || p->dstPos.x + p->extent.width > p->dstPtr.pitch) {
    return cudaErrorInvalidPitchValue;
  }
  const size_t s_slice = p->srcPtr.pitch * p->srcPtr.ysize;
  const size_t d_slice = p->dstPtr.pitch * p->dstPtr.ysize;
  const uint8_t* src_base = static_cast<const uint8_t*>(p->srcPtr.ptr);
  uint8_t* dst_base = static_cast<uint8_t*>(p->dstPtr.ptr);
  for (size_t z = 0; z < p->extent.depth; ++z) {
    for (size_t y = 0; y < p->extent.height; ++y) {
      const uint8_t* sp = src_base + (p->srcPos.z + z) * s_slice + (p->srcPos.y + y) * p->srcPtr.pitch + p->srcPos.x;
      uint8_t* dp = dst_base + (p->dstPos.z + z) * d_slice + (p->dstPos.y + y) * p->dstPtr.pitch + p->dstPos.x;
      if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dp), p->extent.width) ||
          !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(sp), p->extent.width)) {
        return cudaErrorInvalidValue;
      }
      memmove(dp, sp, p->extent.width);
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy3D(const struct cudaMemcpy3DParms* p) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_3d_rt_locked(s, p));
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memcpy_3d_rt_locked(s, p));
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (count == 0) return cudaSuccess;
  if (!devPtr || !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(devPtr), count)) return rt_ret(cudaErrorInvalidValue);
  memset(devPtr, value & 0xFF, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (count == 0) return cudaSuccess;
  if (!devPtr || !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(devPtr), count)) return rt_ret(cudaErrorInvalidValue);
  memset(devPtr, value & 0xFF, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memset_2d_locked(s, devPtr, pitch, value, width, height));
}

cudaError_t CUDARTAPI cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memset_2d_locked(s, devPtr, pitch, value, width, height));
}

static cudaError_t do_memset_3d_locked(const RuntimeState& s, struct cudaPitchedPtr pp, int value, struct cudaExtent ext) {
  if (ext.width > pp.pitch) return cudaErrorInvalidValue;
  if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return cudaSuccess;
  if (!pp.ptr) return cudaErrorInvalidValue;
  const size_t slice = pp.pitch * pp.ysize;
  uint8_t* base = static_cast<uint8_t*>(pp.ptr);
  for (size_t z = 0; z < ext.depth; ++z) {
    for (size_t y = 0; y < ext.height; ++y) {
      uint8_t* row = base + z * slice + y * pp.pitch;
      if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(row), ext.width)) return cudaErrorInvalidValue;
      memset(row, value & 0xFF, ext.width);
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memset_3d_locked(s, pitchedDevPtr, value, extent));
}

cudaError_t CUDARTAPI cudaMemset3DAsync(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memset_3d_locked(s, pitchedDevPtr, value, extent));
}

cudaError_t CUDARTAPI cudaMemPrefetchAsync(const void* devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || count == 0 || flags != 0) return rt_ret(cudaErrorInvalidValue);
  if (location.type == cudaMemLocationTypeDevice && (location.id < 0 || location.id >= kDeviceCount)) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  if (location.type != cudaMemLocationTypeDevice && location.type != cudaMemLocationTypeHost) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemAdvise(const void* devPtr, size_t count, enum cudaMemoryAdvise advice, struct cudaMemLocation location) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || count == 0) return rt_ret(cudaErrorInvalidValue);
  if (advice < cudaMemAdviseSetReadMostly || advice > cudaMemAdviseUnsetAccessedBy) return rt_ret(cudaErrorInvalidValue);
  if (location.type == cudaMemLocationTypeDevice && (location.id < 0 || location.id >= kDeviceCount)) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  if (location.type != cudaMemLocationTypeDevice && location.type != cudaMemLocationTypeHost &&
      location.type != cudaMemLocationTypeNone) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

/* ============================================================================================
 * CUDA Driver API core (cuda.h)
 * ============================================================================================ */

CUresult CUDAAPI cuInit(unsigned int Flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.driver_initialized = true;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDriverGetVersion(int* driverVersion) {
  if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
  *driverVersion = kDriverVersion;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kCuErrors) / sizeof(kCuErrors[0]); ++i) {
    if (kCuErrors[i].code == code) {
      *pStr = kCuErrors[i].name;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGetErrorString(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kCuErrors) / sizeof(kCuErrors[0]); ++i) {
    if (kCuErrors[i].code == code) {
      *pStr = kCuErrors[i].desc;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetCount(int* count) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  *count = kDeviceCount;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice* device, int ordinal) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (ordinal < 0 || ordinal >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *device = ordinal;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char* name, int len, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const size_t n = strlen(kDeviceName);
  const size_t copy_n = (static_cast<size_t>(len) - 1u < n) ? (static_cast<size_t>(len) - 1u) : n;
  memcpy(name, kDeviceName, copy_n);
  name[copy_n] = '\0';
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceTotalMem_v2(size_t* bytes, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *bytes = kDeviceTotalMem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  return lookup_gb10_attr(static_cast<int>(attrib), pi) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  memcpy(uuid->bytes, kDeviceUuidBytes, 16u);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetPCIBusId(char* pciBusId, int len, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const size_t need = strlen(kDevicePciBusId) + 1u;
  if (static_cast<size_t>(len) < need) return CUDA_ERROR_INVALID_VALUE;
  memcpy(pciBusId, kDevicePciBusId, need);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice* dev, const char* pciBusId) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
  if (!pci_id_matches(pciBusId)) return CUDA_ERROR_INVALID_DEVICE;
  *dev = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice dev, CUdevice peerDev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount || peerDev < 0 || peerDev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *canAccessPeer = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)s.ensure_primary_locked();
  s.primary_refcount++;
  *pctx = s.primary_ctx_handle();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (s.primary_refcount > 0) {
    s.primary_refcount--;
    if (s.primary_refcount == 0) s.primary_active = false;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (flags) *flags = s.primary_flags;
  if (active) *active = s.primary_active ? 1 : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if ((flags & ~CU_CTX_FLAGS_MASK) != 0) return CUDA_ERROR_INVALID_VALUE;
  if (s.primary_active) return CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE;
  s.primary_flags = flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const CUcontext pctx = s.primary_ctx_handle();
  s.free_device_resources_locked();
  for (auto it = g_tls.ctx_stack.begin(); it != g_tls.ctx_stack.end();) {
    if (*it == pctx) it = g_tls.ctx_stack.erase(it);
    else ++it;
  }
  return CUDA_SUCCESS;
}

/* ---- Driver Contexts ---------------------------------------------------------------------- */

static CUresult do_ctx_create(CUcontext* pctx, unsigned int flags, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx || (flags & ~CU_CTX_FLAGS_MASK) != 0) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const CUcontext h = reinterpret_cast<CUcontext>(static_cast<uintptr_t>(s.next_ctx_handle));
  s.next_ctx_handle += 8u;
  ContextRecord rec;
  rec.dev = dev;
  rec.flags = flags;
  rec.is_primary = false;
  init_default_limits(rec.limits);
  s.contexts.emplace(h, rec);
  g_tls.ctx_stack.push_back(h);
  *pctx = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxCreate_v3(CUcontext* pctx, CUexecAffinityParam* paramsArray, int numParams, unsigned int flags, CUdevice dev) {
  if (numParams < 0 || (numParams > 0 && !paramsArray)) return CUDA_ERROR_INVALID_VALUE;
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxCreate_v4(CUcontext* pctx, CUctxCreateParams* ctxCreateParams, unsigned int flags, CUdevice dev) {
  if (ctxCreateParams && ctxCreateParams->numExecAffinityParams > 0 && !ctxCreateParams->execAffinityParams) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxDestroy_v2(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx) return CUDA_ERROR_INVALID_CONTEXT;
  auto it = s.contexts.find(ctx);
  if (it == s.contexts.end() || it->second.is_primary) return CUDA_ERROR_INVALID_CONTEXT;
  s.contexts.erase(it);
  if (!g_tls.ctx_stack.empty() && g_tls.ctx_stack.back() == ctx) {
    g_tls.ctx_stack.pop_back();
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPushCurrent_v2(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx || s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  g_tls.ctx_stack.push_back(ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent_v2(CUcontext* pctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (g_tls.ctx_stack.empty()) {
    if (pctx) *pctx = nullptr;
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  const CUcontext top = g_tls.ctx_stack.back();
  g_tls.ctx_stack.pop_back();
  if (pctx) *pctx = top;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx) {
    if (!g_tls.ctx_stack.empty()) g_tls.ctx_stack.pop_back();
    return CUDA_SUCCESS;
  }
  if (s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  if (g_tls.ctx_stack.empty()) g_tls.ctx_stack.push_back(ctx);
  else g_tls.ctx_stack.back() = ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext* pctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevice(CUdevice* device) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  *device = ctx->dev;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSynchronize(void) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetFlags(unsigned int* flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  *flags = ctx->flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (leastPriority) *leastPriority = kLeastStreamPriority;
  if (greatestPriority) *greatestPriority = kGreatestStreamPriority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetLimit(size_t* pvalue, CUlimit limit) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(get_limit_locked(*ctx, static_cast<int>(limit), pvalue));
}

CUresult CUDAAPI cuCtxSetLimit(CUlimit limit, size_t value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(set_limit_locked(*ctx, static_cast<int>(limit), value));
}

CUresult CUDAAPI cuCtxGetCacheConfig(CUfunc_cache* pconfig) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
  *pconfig = static_cast<CUfunc_cache>(ctx->cache_cfg);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCacheConfig(CUfunc_cache config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (config < CU_FUNC_CACHE_PREFER_NONE || config > CU_FUNC_CACHE_PREFER_EQUAL) return CUDA_ERROR_INVALID_VALUE;
  ctx->cache_cfg = static_cast<cudaFuncCache>(config);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetSharedMemConfig(CUsharedconfig* pConfig) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
  *pConfig = static_cast<CUsharedconfig>(ctx->smem_cfg);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetSharedMemConfig(CUsharedconfig config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (config < CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE || config > CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  ctx->smem_cfg = (config == CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE) ? cudaSharedMemBankSizeFourByte
                                                                     : static_cast<cudaSharedMemConfig>(config);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetApiVersion(CUcontext ctx, unsigned int* version) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  CUcontext target = ctx ? ctx : (g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back());
  if (!target || s.contexts.find(target) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  *version = kCtxApiVersion;
  return CUDA_SUCCESS;
}

/* ---- Driver Memory Allocation, Copies, Memset, and Pointer Attributes --------------------- */

CUresult CUDAAPI cuMemGetInfo_v2(size_t* free_bytes, size_t* total_bytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const size_t free_est = (kDeviceTotalMem > s.allocated_bytes) ? (kDeviceTotalMem - s.allocated_bytes) : 0u;
  if (free_bytes) *free_bytes = free_est;
  if (total_bytes) *total_bytes = kDeviceTotalMem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (pPitch) *pPitch = 0u;
  if (!dptr || !pPitch || WidthInBytes == 0 || Height == 0) return CUDA_ERROR_INVALID_VALUE;
  if (ElementSizeBytes != 4u && ElementSizeBytes != 8u && ElementSizeBytes != 16u) return CUDA_ERROR_INVALID_VALUE;
  const size_t pitch = align_up(WidthInBytes, kPitchAlignment);
  if (pitch < WidthInBytes || Height > (SIZE_MAX / pitch)) return CUDA_ERROR_OUT_OF_MEMORY;
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, pitch * Height, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  *pPitch = pitch;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFree_v2(CUdeviceptr dptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dptr)), false));
}

CUresult CUDAAPI cuMemGetAddressRange_v2(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const AllocRecord* rec = s.find_alloc_locked(static_cast<uintptr_t>(dptr));
  if (!rec || rec->kind == AllocKind::HostPinned) {
    if (pbase) *pbase = 0u;
    if (psize) *psize = 0u;
    return CUDA_ERROR_NOT_FOUND;
  }
  if (pbase) *pbase = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(rec->ptr));
  if (psize) *psize = rec->size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostAlloc(void** pp, size_t bytesize, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED;
  if (!pp || bytesize == 0 || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  return rt_to_cu(do_alloc_locked(s, pp, bytesize, AllocKind::HostPinned, Flags, g_tls.ctx_stack.back()));
}

CUresult CUDAAPI cuMemAllocHost_v2(void** pp, size_t bytesize) {
  return cuMemHostAlloc(pp, bytesize, 0u);
}

CUresult CUDAAPI cuMemFreeHost(void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_free_locked(s, p, true));
}

CUresult CUDAAPI cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pdptr || !p || Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned) {
      *pdptr = static_cast<CUdeviceptr>(addr);
      return CUDA_SUCCESS;
    }
  }
  if (s.find_host_reg_locked(addr) != nullptr) {
    *pdptr = static_cast<CUdeviceptr>(addr);
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostGetFlags(unsigned int* pFlags, void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned) {
      *pFlags = rec->flags;
      return CUDA_SUCCESS;
    }
  }
  if (const HostRegRecord* reg = s.find_host_reg_locked(addr)) {
    *pFlags = reg->flags;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_READ_ONLY;
  if (!p || bytesize == 0 || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (s.host_reg_overlaps_locked(addr, bytesize)) return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
  s.host_regs.emplace(addr, HostRegRecord{p, bytesize, Flags});
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostUnregister(void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.host_regs.find(reinterpret_cast<uintptr_t>(p));
  if (it == s.host_regs.end()) return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
  s.host_regs.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dptr || bytesize == 0 || (flags != CU_MEM_ATTACH_GLOBAL && flags != CU_MEM_ATTACH_HOST)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Managed, flags, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return rt_to_cu(do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dptr)), false));
}

CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(src)), ByteCount));
}

CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(src)), ByteCount));
}

CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount));
}

CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoH_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return rt_to_cu(do_memcpy_1d_locked(s, dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
  return cuMemcpy(dstDevice, srcDevice, ByteCount);
}

CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
  return cuMemcpyAsync(dstDevice, srcDevice, ByteCount, hStream);
}

static CUresult do_cu_memcpy_2d_locked(const RuntimeState& s, const CUDA_MEMCPY2D* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  if (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
    fprintf(stderr, "cuda_emu: cuMemcpy2D with CUarray is not supported (owned by Texture/Surface lanes)\n");
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (p->WidthInBytes == 0 || p->Height == 0) return CUDA_SUCCESS;
  const size_t spitch = p->srcPitch ? p->srcPitch : p->WidthInBytes;
  const size_t dpitch = p->dstPitch ? p->dstPitch : p->WidthInBytes;
  if (p->WidthInBytes > spitch || p->WidthInBytes > dpitch) return CUDA_ERROR_INVALID_VALUE;
  const void* src = cu_src_ptr(p->srcMemoryType, p->srcHost, p->srcDevice, p->srcXInBytes, p->srcY, 0, spitch, 0);
  void* dst = cu_dst_ptr(p->dstMemoryType, p->dstHost, p->dstDevice, p->dstXInBytes, p->dstY, 0, dpitch, 0);
  return rt_to_cu(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, p->WidthInBytes, p->Height, false));
}

CUresult CUDAAPI cuMemcpy2D_v2(const CUDA_MEMCPY2D* pCopy) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_cu_memcpy_2d_locked(s, pCopy);
}

CUresult CUDAAPI cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* pCopy) {
  return cuMemcpy2D_v2(pCopy);
}

CUresult CUDAAPI cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return do_cu_memcpy_2d_locked(s, pCopy);
}

static CUresult do_cu_memcpy_3d_locked(const RuntimeState& s, const CUDA_MEMCPY3D* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  if (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
    fprintf(stderr, "cuda_emu: cuMemcpy3D with CUarray is not supported (owned by Texture/Surface lanes)\n");
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (p->WidthInBytes == 0 || p->Height == 0 || p->Depth == 0) return CUDA_SUCCESS;
  const size_t spitch = p->srcPitch ? p->srcPitch : p->WidthInBytes;
  const size_t dpitch = p->dstPitch ? p->dstPitch : p->WidthInBytes;
  const size_t sh = p->srcHeight ? p->srcHeight : p->Height;
  const size_t dh = p->dstHeight ? p->dstHeight : p->Height;
  if (p->WidthInBytes > spitch || p->WidthInBytes > dpitch) return CUDA_ERROR_INVALID_VALUE;
  for (size_t z = 0; z < p->Depth; ++z) {
    for (size_t y = 0; y < p->Height; ++y) {
      const void* sp = cu_src_ptr(p->srcMemoryType, p->srcHost, p->srcDevice, p->srcXInBytes, p->srcY + y, p->srcZ + z, spitch, sh);
      void* dp = cu_dst_ptr(p->dstMemoryType, p->dstHost, p->dstDevice, p->dstXInBytes, p->dstY + y, p->dstZ + z, dpitch, dh);
      const cudaError_t r = do_memcpy_1d_locked(s, dp, sp, p->WidthInBytes);
      if (r != cudaSuccess) return rt_to_cu(r);
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy3D_v2(const CUDA_MEMCPY3D* pCopy) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_cu_memcpy_3d_locked(s, pCopy);
}

CUresult CUDAAPI cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return do_cu_memcpy_3d_locked(s, pCopy);
}

static CUresult do_memset_elem_locked(const RuntimeState& s, CUdeviceptr dst, size_t pitch, size_t width, size_t height,
                                      uint32_t val, size_t elem_bytes) {
  if (width == 0 || height == 0) return CUDA_SUCCESS;
  if (dst == 0 || (dst & (elem_bytes - 1u)) != 0) return CUDA_ERROR_INVALID_VALUE;
  const size_t row_bytes = width * elem_bytes;
  if (height > 1u && (pitch < row_bytes || (pitch & (elem_bytes - 1u)) != 0)) return CUDA_ERROR_INVALID_VALUE;
  const size_t eff_pitch = (height > 1u) ? pitch : row_bytes;
  const size_t span = (height - 1u) * eff_pitch + row_bytes;
  if (!range_within_tracked_locked(s, static_cast<uintptr_t>(dst), span)) return CUDA_ERROR_INVALID_VALUE;
  uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst));
  for (size_t y = 0; y < height; ++y) {
    uint8_t* row = base + y * eff_pitch;
    if (elem_bytes == 1u) {
      memset(row, static_cast<int>(val & 0xFFu), width);
    } else if (elem_bytes == 2u) {
      const uint16_t u16 = static_cast<uint16_t>(val & 0xFFFFu);
      for (size_t x = 0; x < width; ++x) memcpy(row + x * 2u, &u16, 2u);
    } else {
      for (size_t x = 0; x < width; ++x) memcpy(row + x * 4u, &val, 4u);
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N, N, 1u, uc, 1u);
}

CUresult CUDAAPI cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N * 2u, N, 1u, us, 2u);
}

CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N * 4u, N, 1u, ui, 4u);
}

CUresult CUDAAPI cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (Width > dstPitch) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, uc, 1u);
}

CUresult CUDAAPI cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (Width * 2u > dstPitch || (dstPitch & 1u) != 0) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, us, 2u);
}

CUresult CUDAAPI cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (Width * 4u > dstPitch || (dstPitch & 3u) != 0) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, ui, 4u);
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return do_memset_elem_locked(s, dstDevice, N, N, 1u, uc, 1u);
}

CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return do_memset_elem_locked(s, dstDevice, N * 2u, N, 1u, us, 2u);
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return do_memset_elem_locked(s, dstDevice, N * 4u, N, 1u, ui, 4u);
}

CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (Width > dstPitch) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, uc, 1u);
}

CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (Width * 2u > dstPitch || (dstPitch & 1u) != 0) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, us, 2u);
}

CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (Width * 4u > dstPitch || (dstPitch & 3u) != 0) return CUDA_ERROR_INVALID_VALUE;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, ui, 4u);
}

static CUresult query_ptr_attr_locked(const RuntimeState& s, void* data, CUpointer_attribute attr, CUdeviceptr ptr) {
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  const AllocRecord* rec = s.find_alloc_locked(addr);
  const HostRegRecord* reg = rec ? nullptr : s.find_host_reg_locked(addr);
  switch (attr) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: {
      CUcontext c = rec ? rec->ctx : (reg ? s.primary_ctx_handle() : nullptr);
      memcpy(data, &c, sizeof(c));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: {
      unsigned int mt = 0u;
      if (rec) {
        mt = (rec->kind == AllocKind::HostPinned) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
      } else if (reg) {
        mt = CU_MEMORYTYPE_HOST;
      } else {
        return CUDA_ERROR_INVALID_VALUE;
      }
      memcpy(data, &mt, sizeof(mt));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: {
      if (!rec && !reg) return CUDA_ERROR_INVALID_VALUE;
      memcpy(data, &ptr, sizeof(ptr));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_HOST_POINTER: {
      if (rec && rec->kind == AllocKind::Device) return CUDA_ERROR_INVALID_VALUE;
      if (!rec && !reg) return CUDA_ERROR_INVALID_VALUE;
      void* hp = reinterpret_cast<void*>(addr);
      memcpy(data, &hp, sizeof(hp));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_IS_MANAGED: {
      unsigned int m = (rec && rec->kind == AllocKind::Managed) ? 1u : 0u;
      memcpy(data, &m, sizeof(m));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: {
      int d = rec ? rec->device : (reg ? 0 : -1);
      memcpy(data, &d, sizeof(d));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: {
      if (!rec && !reg) return CUDA_ERROR_INVALID_VALUE;
      CUdeviceptr start = rec ? static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(rec->ptr))
                              : static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(reg->ptr));
      memcpy(data, &start, sizeof(start));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: {
      if (!rec && !reg) return CUDA_ERROR_INVALID_VALUE;
      size_t sz = rec ? rec->size : reg->size;
      memcpy(data, &sz, sizeof(sz));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_BUFFER_ID: {
      unsigned long long bid = rec ? static_cast<unsigned long long>(rec->buffer_id) : 0ull;
      memcpy(data, &bid, sizeof(bid));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MAPPED: {
      unsigned int mapped = (rec || reg) ? 1u : 0u;
      memcpy(data, &mapped, sizeof(mapped));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      unsigned int sync_val = rec ? rec->sync_memops : (reg ? reg->sync_memops : 0u);
      memcpy(data, &sync_val, sizeof(sync_val));
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuPointerGetAttribute(void* data, CUpointer_attribute attribute, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return query_ptr_attr_locked(s, data, attribute, ptr);
}

CUresult CUDAAPI cuPointerGetAttributes(unsigned int numAttributes, CUpointer_attribute* attributes, void** data, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (numAttributes > 0 && (!attributes || !data)) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned int i = 0; i < numAttributes; ++i) {
    const CUresult r = query_ptr_attr_locked(s, data[i], attributes[i], ptr);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuPointerSetAttribute(const void* value, CUpointer_attribute attribute, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!value || ptr == 0) return CUDA_ERROR_INVALID_VALUE;
  if (attribute == CU_POINTER_ATTRIBUTE_SYNC_MEMOPS) {
    unsigned int v = 0u;
    memcpy(&v, value, sizeof(v));
    const uintptr_t addr = static_cast<uintptr_t>(ptr);
    if (AllocRecord* rec = s.find_alloc_mut_locked(addr)) {
      rec->sync_memops = v ? 1u : 0u;
      return CUDA_SUCCESS;
    }
    if (HostRegRecord* reg = s.find_host_reg_mut_locked(addr)) {
      reg->sync_memops = v ? 1u : 0u;
      return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- Driver Streams & Events -------------------------------------------------------------- */

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!phStream || (flags & ~CU_STREAM_NON_BLOCKING) != 0) return CUDA_ERROR_INVALID_VALUE;
  const CUstream h = reinterpret_cast<CUstream>(static_cast<uintptr_t>(s.next_stream_handle));
  s.next_stream_handle += 8u;
  StreamRecord rec;
  rec.id = s.next_stream_id++;
  rec.flags = flags;
  rec.priority = clamp_priority(priority);
  rec.device = ctx->dev;
  rec.ctx = g_tls.ctx_stack.back();
  s.streams.emplace(h, rec);
  *phStream = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreate(CUstream* phStream, unsigned int Flags) {
  return cuStreamCreateWithPriority(phStream, Flags, 0);
}

CUresult CUDAAPI cuStreamDestroy_v2(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (s.is_builtin_stream(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  s.streams.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return s.valid_stream_locked(hStream) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return s.valid_stream_locked(hStream) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (Flags != CU_EVENT_WAIT_DEFAULT && Flags != CU_EVENT_WAIT_EXTERNAL) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!hEvent || s.events.find(hEvent) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int* flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *flags = CU_STREAM_DEFAULT; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *flags = it->second.flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int* priority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!priority) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *priority = 0; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *priority = it->second.priority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetCtx(CUstream hStream, CUcontext* pctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *pctx = g_tls.ctx_stack.back(); return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *pctx = it->second.ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetId(CUstream hStream, unsigned long long* streamId) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!streamId) return CUDA_ERROR_INVALID_VALUE;
  if (hStream == nullptr) { *streamId = 7ull; return CUDA_SUCCESS; }
  if (hStream == CU_STREAM_LEGACY) { *streamId = 8ull; return CUDA_SUCCESS; }
  if (hStream == CU_STREAM_PER_THREAD) { *streamId = 9ull; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *streamId = static_cast<unsigned long long>(it->second.id);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamAddCallback(CUstream hStream, CUstreamCallback callback, void* userData, unsigned int flags) {
  if (!callback || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  }
  CallbackGuard guard;
  callback(hStream, CUDA_SUCCESS, userData);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void* userData) {
  if (!fn) return CUDA_ERROR_INVALID_VALUE;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  }
  CallbackGuard guard;
  fn(userData);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus* captureStatus) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  *captureStatus = CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventCreate(CUevent* phEvent, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS;
  if (!phEvent || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  if ((Flags & CU_EVENT_INTERPROCESS) != 0 && (Flags & CU_EVENT_DISABLE_TIMING) == 0) return CUDA_ERROR_INVALID_VALUE;
  const CUevent h = reinterpret_cast<CUevent>(static_cast<uintptr_t>(s.next_event_handle));
  s.next_event_handle += 8u;
  EventRecord rec;
  rec.flags = Flags;
  rec.recorded = false;
  rec.timestamp_ns = 0;
  rec.device = ctx->dev;
  rec.ctx = g_tls.ctx_stack.back();
  s.events.emplace(h, rec);
  *phEvent = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventDestroy_v2(CUevent hEvent) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.events.find(hEvent);
  if (it == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  s.events.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (flags != CU_EVENT_RECORD_DEFAULT && flags != CU_EVENT_RECORD_EXTERNAL) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.events.find(hEvent);
  if (it == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  it->second.recorded = true;
  if ((it->second.flags & CU_EVENT_DISABLE_TIMING) == 0) it->second.timestamp_ns = now_ns();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  return cuEventRecordWithFlags(hEvent, hStream, CU_EVENT_RECORD_DEFAULT);
}

CUresult CUDAAPI cuEventSynchronize(CUevent hEvent) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hEvent || s.events.find(hEvent) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventQuery(CUevent hEvent) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hEvent || s.events.find(hEvent) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventElapsedTime_v2(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
  auto is = hStart ? s.events.find(hStart) : s.events.end();
  auto ie = hEnd ? s.events.find(hEnd) : s.events.end();
  if (is == s.events.end() || ie == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (!is->second.recorded || !ie->second.recorded) return CUDA_ERROR_INVALID_HANDLE;
  if (((is->second.flags | ie->second.flags) & CU_EVENT_DISABLE_TIMING) != 0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  *pMilliseconds = static_cast<float>(static_cast<double>(ie->second.timestamp_ns - is->second.timestamp_ns) * 1e-6);
  return CUDA_SUCCESS;
}

#undef cuEventElapsedTime
CUresult CUDAAPI cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
  return cuEventElapsedTime_v2(pMilliseconds, hStart, hEnd);
}

}  // extern "C"

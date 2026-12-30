#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                               \
  do {                                                                            \
    if (!(expr)) {                                                                \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

void cb_graphics(void* ud) {
  int* out = static_cast<int*>(ud);
  cudaGraphicsResource_t r = nullptr;
  void* p = nullptr;
  size_t sz = 0;
  cudaArray_t arr = nullptr;
  cudaMipmappedArray_t marr = nullptr;
  out[0] = static_cast<int>(cudaGraphicsUnregisterResource(r));
  out[1] = static_cast<int>(cudaGraphicsResourceSetMapFlags(r, cudaGraphicsMapFlagsNone));
  out[2] = static_cast<int>(cudaGraphicsMapResources(0, nullptr, 0));
  out[3] = static_cast<int>(cudaGraphicsUnmapResources(0, nullptr, 0));
  out[4] = static_cast<int>(cudaGraphicsResourceGetMappedPointer(&p, &sz, r));
  out[5] = static_cast<int>(cudaGraphicsSubResourceGetMappedArray(&arr, r, 0, 0));
  out[6] = static_cast<int>(cudaGraphicsResourceGetMappedMipmappedArray(&marr, r));
}

void test_pre_init_driver() {
  CUdeviceptr dptr = 0x1111u;
  size_t dsz = 42u;
  CUarray carr = nullptr;
  CUmipmappedArray cmarr = nullptr;
  CHECK(cuGraphicsUnregisterResource(nullptr) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsResourceSetMapFlags(nullptr, CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsMapResources(0, nullptr, nullptr) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsUnmapResources(0, nullptr, nullptr) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsResourceGetMappedPointer(&dptr, &dsz, nullptr) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsSubResourceGetMappedArray(&carr, nullptr, 0, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuGraphicsResourceGetMappedMipmappedArray(&cmarr, nullptr) == CUDA_ERROR_NOT_INITIALIZED);

  CUlogicalEndpointId le = 0;
  cuuint64_t align = 0, maxsz = 0;
  CUlogicalEndpointProp prop = {};
  int st = -1;
  CHECK(cuLogicalEndpointIdReserve(&le, 1) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointIdRelease(1, 1) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointGetLimits(&align, &maxsz, &prop) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointCreate(1, &prop) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointAddDevice(1, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointDestroy(1) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointBindAddr(1, 0, 0, nullptr, 0, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointBindMem(1, 0, 0, 0, 0, 0, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointUnbind(1, 0, 0, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointExport(nullptr, 1, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointImport(1, nullptr, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLogicalEndpointQuery(1, 1, &st) == CUDA_ERROR_NOT_INITIALIZED);
}

void test_runtime_and_driver_graphics() {
  CHECK(cudaFree(nullptr) == cudaSuccess);
  CHECK(cuInit(0) == CUDA_SUCCESS);

  cudaStream_t s = nullptr;
  CHECK(cudaStreamCreate(&s) == cudaSuccess);
  cudaStream_t bad_s = reinterpret_cast<cudaStream_t>(0x5678);
  cudaGraphicsResource_t null_r = nullptr;

  CHECK(cudaGraphicsUnregisterResource(nullptr) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGraphicsResourceSetMapFlags(nullptr, cudaGraphicsMapFlagsNone) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGraphicsResourceSetMapFlags(nullptr, 99u) == cudaErrorInvalidResourceHandle);

  CHECK(cudaGraphicsMapResources(0, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsMapResources(0, &null_r, s) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsMapResources(-1, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsMapResources(1, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsMapResources(1, &null_r, 0) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGraphicsMapResources(1, &null_r, bad_s) == cudaErrorInvalidResourceHandle);

  CHECK(cudaGraphicsUnmapResources(0, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsUnmapResources(0, &null_r, s) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsUnmapResources(-1, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsUnmapResources(1, nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsUnmapResources(1, &null_r, 0) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGraphicsUnmapResources(1, &null_r, bad_s) == cudaErrorInvalidResourceHandle);

  /* GetMappedPointer zeroes non-null outputs even on 400; Array/MipmappedArray preserve outputs. */
  void* ptr = reinterpret_cast<void*>(0xdeadbeef);
  size_t sz = 777;
  CHECK(cudaGraphicsResourceGetMappedPointer(&ptr, &sz, nullptr) == cudaErrorInvalidResourceHandle);
  CHECK(ptr == nullptr && sz == 0);
  CHECK(cudaGraphicsResourceGetMappedPointer(nullptr, &sz, nullptr) == cudaErrorInvalidResourceHandle);
  CHECK(cudaGraphicsResourceGetMappedPointer(&ptr, nullptr, nullptr) == cudaErrorInvalidResourceHandle);

  cudaArray_t arr = reinterpret_cast<cudaArray_t>(0xdeadbeef);
  CHECK(cudaGraphicsSubResourceGetMappedArray(&arr, nullptr, 0, 0) == cudaErrorInvalidResourceHandle);
  CHECK(arr == reinterpret_cast<cudaArray_t>(0xdeadbeef));
  CHECK(cudaGraphicsSubResourceGetMappedArray(nullptr, nullptr, 0, 0) == cudaErrorInvalidResourceHandle);

  cudaMipmappedArray_t marr = reinterpret_cast<cudaMipmappedArray_t>(0xdeadbeef);
  CHECK(cudaGraphicsResourceGetMappedMipmappedArray(&marr, nullptr) == cudaErrorInvalidResourceHandle);
  CHECK(marr == reinterpret_cast<cudaMipmappedArray_t>(0xdeadbeef));
  CHECK(cudaGraphicsResourceGetMappedMipmappedArray(nullptr, nullptr) == cudaErrorInvalidResourceHandle);

  /* Validation failures during stream capture do NOT invalidate capture (GB10 measured). */
  CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal) == cudaSuccess);
  CHECK(cudaGraphicsMapResources(0, nullptr, s) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsUnmapResources(0, nullptr, s) == cudaErrorInvalidValue);
  CHECK(cudaGraphicsMapResources(1, &null_r, s) == cudaErrorInvalidResourceHandle);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  CHECK(cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusActive);
  cudaGraph_t g = nullptr;
  CHECK(cudaStreamEndCapture(s, &g) == cudaSuccess && g != nullptr);
  CHECK(cudaGraphDestroy(g) == cudaSuccess);

  /* Host callback returns cudaErrorNotPermitted (800). */
  int cb_out[7] = {-1, -1, -1, -1, -1, -1, -1};
  CHECK(cudaLaunchHostFunc(s, cb_graphics, cb_out) == cudaSuccess);
  CHECK(cudaStreamSynchronize(s) == cudaSuccess);
  for (int i = 0; i < 7; ++i) CHECK(cb_out[i] == cudaErrorNotPermitted);

  /* Driver Graphics Interop */
  CUgraphicsResource cnull = nullptr;
  CUstream cs = reinterpret_cast<CUstream>(s);
  CHECK(cuGraphicsUnregisterResource(nullptr) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuGraphicsResourceSetMapFlags(nullptr, CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuGraphicsResourceSetMapFlags(nullptr, 99u) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuGraphicsMapResources(0, nullptr, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsMapResources(0, &cnull, cs) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsMapResources(1, nullptr, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsMapResources(1, &cnull, nullptr) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuGraphicsUnmapResources(0, nullptr, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsUnmapResources(0, &cnull, cs) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsUnmapResources(1, nullptr, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGraphicsUnmapResources(1, &cnull, nullptr) == CUDA_ERROR_INVALID_HANDLE);

  CUdeviceptr dptr = 0xdeadbeefULL;
  size_t dsz = 777;
  CHECK(cuGraphicsResourceGetMappedPointer(&dptr, &dsz, nullptr) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(dptr == 0 && dsz == 0);
  CUarray carr = reinterpret_cast<CUarray>(0xdeadbeef);
  CHECK(cuGraphicsSubResourceGetMappedArray(&carr, nullptr, 0, 0) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(carr == reinterpret_cast<CUarray>(0xdeadbeef));
  CUmipmappedArray cmarr = reinterpret_cast<CUmipmappedArray>(0xdeadbeef);
  CHECK(cuGraphicsResourceGetMappedMipmappedArray(&cmarr, nullptr) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cmarr == reinterpret_cast<CUmipmappedArray>(0xdeadbeef));

  CHECK(cudaStreamDestroy(s) == cudaSuccess);
}

void test_logical_endpoints() {
  /* Struct layout parity with CUDA 13.5 */
  CHECK(sizeof(CUlogicalEndpointId) == 4);
  CHECK(sizeof(CUlogicalEndpointFabricHandle) == 64);
  CHECK(sizeof(CUlogicalEndpointProp) == 24);

  /* Reserve IDs & validation */
  CUlogicalEndpointId base = 0;
  CHECK(cuLogicalEndpointIdReserve(nullptr, 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointIdReserve(&base, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointIdReserve(&base, 2) == CUDA_SUCCESS && base != 0);

  /* Query before creation: both reserved, neither created -> queryStatus == 0 */
  int qst = -1;
  CHECK(cuLogicalEndpointQuery(base, 2, &qst) == CUDA_SUCCESS && qst == 0);
  CHECK(cuLogicalEndpointQuery(base, 0, &qst) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointQuery(base, 2, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointQuery(base + 100, 1, &qst) == CUDA_ERROR_INVALID_VALUE);

  /* GetLimits: Unicast succeeds with 2 MiB alignment; Multicast & Fabric fail closed with 801 */
  CUlogicalEndpointProp uprop = {};
  uprop.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
  uprop.unicast.device = 0;
  uprop.size = 4u * 1024u * 1024u;
  uprop.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE;
  uprop.flags = CU_LOGICAL_ENDPOINT_FLAG_NONE;

  cuuint64_t bind_align = 0, max_size = 0;
  CHECK(cuLogicalEndpointGetLimits(&bind_align, &max_size, &uprop) == CUDA_SUCCESS);
  CHECK(bind_align == 2u * 1024u * 1024u && max_size > uprop.size);
  CHECK(cuLogicalEndpointGetLimits(nullptr, &max_size, &uprop) == CUDA_ERROR_INVALID_VALUE);

  CUlogicalEndpointProp mprop = {};
  mprop.type = CU_LOGICAL_ENDPOINT_TYPE_MULTICAST;
  mprop.multicast.numDevices = 2;
  mprop.size = bind_align;
  CHECK(cuLogicalEndpointGetLimits(&bind_align, &max_size, &mprop) == CUDA_ERROR_NOT_SUPPORTED);
  CHECK(cuLogicalEndpointCreate(base, &mprop) == CUDA_ERROR_NOT_SUPPORTED);

  CUlogicalEndpointProp fprop = uprop;
  fprop.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
  CHECK(cuLogicalEndpointGetLimits(&bind_align, &max_size, &fprop) == CUDA_ERROR_NOT_SUPPORTED);
  CHECK(cuLogicalEndpointCreate(base, &fprop) == CUDA_ERROR_NOT_SUPPORTED);

  CUlogicalEndpointProp bad_dev = uprop;
  bad_dev.unicast.device = 9;
  CHECK(cuLogicalEndpointCreate(base, &bad_dev) == CUDA_ERROR_INVALID_DEVICE);

  CUlogicalEndpointProp unaligned = uprop;
  unaligned.size = 4096u;
  CHECK(cuLogicalEndpointCreate(base, &unaligned) == CUDA_ERROR_INVALID_VALUE);

  /* Create unicast endpoint on base, query single vs range */
  CHECK(cuLogicalEndpointCreate(base, &uprop) == CUDA_SUCCESS);
  CHECK(cuLogicalEndpointCreate(base, &uprop) == CUDA_ERROR_INVALID_VALUE); /* duplicate */
  CHECK(cuLogicalEndpointQuery(base, 1, &qst) == CUDA_SUCCESS && qst == 1);
  CHECK(cuLogicalEndpointQuery(base, 2, &qst) == CUDA_SUCCESS && qst == 0);
  CHECK(cuLogicalEndpointCreate(base + 1, &uprop) == CUDA_SUCCESS);
  CHECK(cuLogicalEndpointQuery(base, 2, &qst) == CUDA_SUCCESS && qst == 1);

  /* AddDevice on unicast -> INVALID_VALUE */
  CHECK(cuLogicalEndpointAddDevice(base, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointAddDevice(base, 9) == CUDA_ERROR_INVALID_DEVICE);

  /* Bind VMM handle (BindMem) at offset 0 and VMM mapped VA (BindAddr) at offset 2 MiB */
  CUmemAllocationProp vprop = {};
  vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  vprop.location.id = 0;
  CUmemGenericAllocationHandle h1 = 0, h2 = 0;
  CHECK(cuMemCreate(&h1, bind_align, &vprop, 0) == CUDA_SUCCESS);
  CHECK(cuMemCreate(&h2, bind_align, &vprop, 0) == CUDA_SUCCESS);
  CUdeviceptr va = 0;
  CHECK(cuMemAddressReserve(&va, bind_align, bind_align, 0, 0) == CUDA_SUCCESS);
  CHECK(cuMemMap(va, bind_align, 0, h2, 0) == CUDA_SUCCESS);
  CUmemAccessDesc ad = {};
  ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  ad.location.id = 0;
  ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK(cuMemSetAccess(va, bind_align, &ad, 1) == CUDA_SUCCESS);

  CHECK(cuLogicalEndpointBindMem(base, 0, 0, h1, 0, bind_align, 0) == CUDA_SUCCESS);
  /* Overlap rejected */
  CHECK(cuLogicalEndpointBindMem(base, 0, 0, h1, 0, bind_align, 0) == CUDA_ERROR_INVALID_VALUE);
  /* Unaligned & out-of-range rejected */
  CHECK(cuLogicalEndpointBindMem(base, 0, 4096, h1, 0, bind_align, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointBindMem(base, 0, bind_align, h1, bind_align, bind_align, 0) == CUDA_ERROR_INVALID_VALUE);

  CHECK(cuLogicalEndpointBindAddr(base, 0, bind_align, reinterpret_cast<void*>(va), bind_align, 0) == CUDA_SUCCESS);
  /* Out-of-endpoint-bounds rejected */
  CHECK(cuLogicalEndpointBindAddr(base, 0, 2 * bind_align, reinterpret_cast<void*>(va), bind_align, 0) == CUDA_ERROR_INVALID_VALUE);
  /* Untracked pointer rejected */
  int stack_var = 0;
  CHECK(cuLogicalEndpointBindAddr(base, 0, 0, &stack_var, bind_align, 0) == CUDA_ERROR_INVALID_VALUE);

  /* Combined enclosing Unbind across both 2 MiB bindings (total 4 MiB) */
  CHECK(cuLogicalEndpointUnbind(base, 0, 4096, bind_align) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointUnbind(base, 0, 0, 2 * bind_align) == CUDA_SUCCESS);
  /* Re-unbind fails (already unbound) */
  CHECK(cuLogicalEndpointUnbind(base, 0, 0, bind_align) == CUDA_ERROR_INVALID_VALUE);

  /* Export & Import fail closed */
  CUlogicalEndpointFabricHandle fh = {};
  CHECK(cuLogicalEndpointExport(&fh, base, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointExport(&fh, base, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) == CUDA_ERROR_NOT_SUPPORTED);
  CHECK(cuLogicalEndpointImport(base, &fh, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) == CUDA_ERROR_INVALID_VALUE);

  /* Release blocked while endpoints still active */
  CHECK(cuLogicalEndpointIdRelease(base, 2) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointDestroy(base) == CUDA_SUCCESS);
  CHECK(cuLogicalEndpointDestroy(base) == CUDA_ERROR_INVALID_VALUE);
  /* Import on free reserved ID fails closed with NOT_SUPPORTED for FABRIC */
  CHECK(cuLogicalEndpointImport(base, &fh, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) == CUDA_ERROR_NOT_SUPPORTED);
  CHECK(cuLogicalEndpointImport(base, &fh, CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_NONE) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLogicalEndpointDestroy(base + 1) == CUDA_SUCCESS);
  CHECK(cuLogicalEndpointIdRelease(base, 2) == CUDA_SUCCESS);
  CHECK(cuLogicalEndpointIdRelease(base, 2) == CUDA_ERROR_INVALID_VALUE);

  /* Cleanup VMM */
  CHECK(cuMemUnmap(va, bind_align) == CUDA_SUCCESS);
  CHECK(cuMemAddressFree(va, bind_align) == CUDA_SUCCESS);
  CHECK(cuMemRelease(h1) == CUDA_SUCCESS);
  CHECK(cuMemRelease(h2) == CUDA_SUCCESS);

  /* cuGetProcAddress_v2 lookup for all 19 new Driver APIs */
  const char* syms[] = {
      "cuGraphicsUnregisterResource",
      "cuGraphicsSubResourceGetMappedArray",
      "cuGraphicsResourceGetMappedMipmappedArray",
      "cuGraphicsResourceGetMappedPointer",
      "cuGraphicsResourceGetMappedPointer_v2",
      "cuGraphicsResourceSetMapFlags",
      "cuGraphicsResourceSetMapFlags_v2",
      "cuGraphicsMapResources",
      "cuGraphicsUnmapResources",
      "cuLogicalEndpointIdReserve",
      "cuLogicalEndpointIdRelease",
      "cuLogicalEndpointCreate",
      "cuLogicalEndpointAddDevice",
      "cuLogicalEndpointDestroy",
      "cuLogicalEndpointBindAddr",
      "cuLogicalEndpointBindMem",
      "cuLogicalEndpointUnbind",
      "cuLogicalEndpointExport",
      "cuLogicalEndpointImport",
      "cuLogicalEndpointGetLimits",
      "cuLogicalEndpointQuery",
  };
  for (const char* name : syms) {
    void* fn = nullptr;
    CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2(name, &fn, 13050, 0, &q) == CUDA_SUCCESS);
    CHECK(q == CU_GET_PROC_ADDRESS_SUCCESS && fn != nullptr);
  }
  /* Version check: 13.5 Logical Endpoint symbol returns VERSION_NOT_SUFFICIENT for 13000 */
  void* fn = nullptr;
  CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CHECK(cuGetProcAddress_v2("cuLogicalEndpointIdReserve", &fn, 13000, 0, &q) == CUDA_SUCCESS);
  CHECK(q == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && fn == nullptr);
}

}  // namespace

int main() {
  test_pre_init_driver();
  test_runtime_and_driver_graphics();
  test_logical_endpoints();
  if (g_failures != 0) {
    fprintf(stderr, "check_graphics_endpoints: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("check_graphics_endpoints: all 7 Runtime + 19 Driver Graphics & Logical Endpoint checks passed\n");
  return 0;
}

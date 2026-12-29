#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

static void cb_graphics_parity(void* ud) {
  int* out = static_cast<int*>(ud);
  cudaGraphicsResource_t r = nullptr;
  void* p = nullptr;
  size_t sz = 0;
  cudaArray_t arr = nullptr;
  cudaMipmappedArray_t marr = nullptr;
  out[0] = static_cast<int>(cudaGraphicsUnregisterResource(r));
  out[1] = static_cast<int>(cudaGraphicsResourceSetMapFlags(r, 0));
  out[2] = static_cast<int>(cudaGraphicsMapResources(0, nullptr, 0));
  out[3] = static_cast<int>(cudaGraphicsUnmapResources(0, nullptr, 0));
  out[4] = static_cast<int>(cudaGraphicsResourceGetMappedPointer(&p, &sz, r));
  out[5] = static_cast<int>(cudaGraphicsSubResourceGetMappedArray(&arr, r, 0, 0));
  out[6] = static_cast<int>(cudaGraphicsResourceGetMappedMipmappedArray(&marr, r));
}

int main() {
  /* Pre-init Driver Graphics checks (before cuInit) */
  CUdeviceptr dptr = 0xdeadbeefULL;
  size_t dsz = 777;
  CUarray carr = reinterpret_cast<CUarray>(0xdeadbeef);
  CUmipmappedArray cmarr = reinterpret_cast<CUmipmappedArray>(0xdeadbeef);
  int preinit[7] = {
      static_cast<int>(cuGraphicsUnregisterResource(nullptr)),
      static_cast<int>(cuGraphicsResourceSetMapFlags(nullptr, 0)),
      static_cast<int>(cuGraphicsMapResources(0, nullptr, nullptr)),
      static_cast<int>(cuGraphicsUnmapResources(0, nullptr, nullptr)),
      static_cast<int>(cuGraphicsResourceGetMappedPointer(&dptr, &dsz, nullptr)),
      static_cast<int>(cuGraphicsSubResourceGetMappedArray(&carr, nullptr, 0, 0)),
      static_cast<int>(cuGraphicsResourceGetMappedMipmappedArray(&cmarr, nullptr)),
  };

  /* Initialize runtime & driver */
  (void)cudaFree(nullptr);
  (void)cuInit(0);
  cudaStream_t s = nullptr;
  (void)cudaStreamCreate(&s);
  cudaGraphicsResource_t null_r = nullptr;

  /* Runtime Graphics checks */
  void* ptr = reinterpret_cast<void*>(0xdeadbeef);
  size_t sz = 777;
  int r_getptr = static_cast<int>(cudaGraphicsResourceGetMappedPointer(&ptr, &sz, nullptr));
  int rt_ptr_zeroed = (ptr == nullptr && sz == 0) ? 1 : 0;

  cudaArray_t arr = reinterpret_cast<cudaArray_t>(0xdeadbeef);
  int r_getarr = static_cast<int>(cudaGraphicsSubResourceGetMappedArray(&arr, nullptr, 0, 0));
  int rt_arr_preserved = (arr == reinterpret_cast<cudaArray_t>(0xdeadbeef)) ? 1 : 0;

  cudaMipmappedArray_t marr = reinterpret_cast<cudaMipmappedArray_t>(0xdeadbeef);
  int r_getmarr = static_cast<int>(cudaGraphicsResourceGetMappedMipmappedArray(&marr, nullptr));
  int rt_marr_preserved = (marr == reinterpret_cast<cudaMipmappedArray_t>(0xdeadbeef)) ? 1 : 0;

  int rt_codes[16] = {
      static_cast<int>(cudaGraphicsUnregisterResource(nullptr)),
      static_cast<int>(cudaGraphicsResourceSetMapFlags(nullptr, 0)),
      static_cast<int>(cudaGraphicsResourceSetMapFlags(nullptr, 99u)),
      static_cast<int>(cudaGraphicsMapResources(0, nullptr, 0)),
      static_cast<int>(cudaGraphicsMapResources(0, &null_r, s)),
      static_cast<int>(cudaGraphicsMapResources(-1, nullptr, 0)),
      static_cast<int>(cudaGraphicsMapResources(1, nullptr, 0)),
      static_cast<int>(cudaGraphicsMapResources(1, &null_r, 0)),
      static_cast<int>(cudaGraphicsUnmapResources(0, nullptr, 0)),
      static_cast<int>(cudaGraphicsUnmapResources(0, &null_r, s)),
      static_cast<int>(cudaGraphicsUnmapResources(-1, nullptr, 0)),
      static_cast<int>(cudaGraphicsUnmapResources(1, nullptr, 0)),
      static_cast<int>(cudaGraphicsUnmapResources(1, &null_r, 0)),
      r_getptr,
      r_getarr,
      r_getmarr,
  };
  int rt_outputs[5] = {
      rt_ptr_zeroed,
      rt_arr_preserved,
      rt_marr_preserved,
      static_cast<int>(cudaGraphicsResourceGetMappedPointer(nullptr, &sz, nullptr)),
      static_cast<int>(cudaGraphicsResourceGetMappedPointer(&ptr, nullptr, nullptr)),
  };

  /* Stream capture non-invalidation on validation errors */
  (void)cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  int cap_m0 = static_cast<int>(cudaGraphicsMapResources(0, nullptr, s));
  int cap_u0 = static_cast<int>(cudaGraphicsUnmapResources(0, nullptr, s));
  int cap_m1 = static_cast<int>(cudaGraphicsMapResources(1, &null_r, s));
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  (void)cudaStreamIsCapturing(s, &cap_st);
  cudaGraph_t g = nullptr;
  int cap_end = static_cast<int>(cudaStreamEndCapture(s, &g));
  if (g) (void)cudaGraphDestroy(g);

  /* Host callback check */
  int cb_out[7] = {-1, -1, -1, -1, -1, -1, -1};
  (void)cudaLaunchHostFunc(s, cb_graphics_parity, cb_out);
  (void)cudaStreamSynchronize(s);

  /* Driver Graphics checks */
  CUgraphicsResource cnull = nullptr;
  CUstream cs = reinterpret_cast<CUstream>(s);
  dptr = 0xdeadbeefULL;
  dsz = 777;
  int cu_getptr = static_cast<int>(cuGraphicsResourceGetMappedPointer(&dptr, &dsz, nullptr));
  int cu_ptr_zeroed = (dptr == 0 && dsz == 0) ? 1 : 0;

  carr = reinterpret_cast<CUarray>(0xdeadbeef);
  int cu_getarr = static_cast<int>(cuGraphicsSubResourceGetMappedArray(&carr, nullptr, 0, 0));
  int cu_arr_preserved = (carr == reinterpret_cast<CUarray>(0xdeadbeef)) ? 1 : 0;

  cmarr = reinterpret_cast<CUmipmappedArray>(0xdeadbeef);
  int cu_getmarr = static_cast<int>(cuGraphicsResourceGetMappedMipmappedArray(&cmarr, nullptr));
  int cu_marr_preserved = (cmarr == reinterpret_cast<CUmipmappedArray>(0xdeadbeef)) ? 1 : 0;

  int cu_codes[14] = {
      static_cast<int>(cuGraphicsUnregisterResource(nullptr)),
      static_cast<int>(cuGraphicsResourceSetMapFlags(nullptr, 0)),
      static_cast<int>(cuGraphicsResourceSetMapFlags(nullptr, 99u)),
      static_cast<int>(cuGraphicsMapResources(0, nullptr, nullptr)),
      static_cast<int>(cuGraphicsMapResources(0, &cnull, cs)),
      static_cast<int>(cuGraphicsMapResources(1, nullptr, nullptr)),
      static_cast<int>(cuGraphicsMapResources(1, &cnull, nullptr)),
      static_cast<int>(cuGraphicsUnmapResources(0, nullptr, nullptr)),
      static_cast<int>(cuGraphicsUnmapResources(0, &cnull, cs)),
      static_cast<int>(cuGraphicsUnmapResources(1, nullptr, nullptr)),
      static_cast<int>(cuGraphicsUnmapResources(1, &cnull, nullptr)),
      cu_getptr,
      cu_getarr,
      cu_getmarr,
  };
  int cu_outputs[5] = {
      cu_ptr_zeroed,
      cu_arr_preserved,
      cu_marr_preserved,
      static_cast<int>(cuGraphicsResourceGetMappedPointer(nullptr, &dsz, nullptr)),
      static_cast<int>(cuGraphicsResourceGetMappedPointer(&dptr, nullptr, nullptr)),
  };

  /* Driver proc address lookup at 13000 for all 7 cuGraphics* symbols */
  const char* gsyms[7] = {
      "cuGraphicsUnregisterResource",
      "cuGraphicsResourceSetMapFlags",
      "cuGraphicsMapResources",
      "cuGraphicsUnmapResources",
      "cuGraphicsResourceGetMappedPointer",
      "cuGraphicsSubResourceGetMappedArray",
      "cuGraphicsResourceGetMappedMipmappedArray",
  };
  int gproc[7] = {};
  for (int i = 0; i < 7; ++i) {
    void* fn = nullptr;
    CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CUresult r = cuGetProcAddress_v2(gsyms[i], &fn, 13000, 0, &st);
    gproc[i] = (r == CUDA_SUCCESS && st == CU_GET_PROC_ADDRESS_SUCCESS && fn != nullptr) ? 1 : 0;
  }

  (void)cudaStreamDestroy(s);

  printf("{\n");
  printf("  \"graphics\": {\n");
  printf("    \"preinit\": [%d,%d,%d,%d,%d,%d,%d],\n",
         preinit[0], preinit[1], preinit[2], preinit[3], preinit[4], preinit[5], preinit[6]);
  printf("    \"rt_codes\": [%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d],\n",
         rt_codes[0], rt_codes[1], rt_codes[2], rt_codes[3], rt_codes[4], rt_codes[5], rt_codes[6], rt_codes[7],
         rt_codes[8], rt_codes[9], rt_codes[10], rt_codes[11], rt_codes[12], rt_codes[13], rt_codes[14], rt_codes[15]);
  printf("    \"rt_outputs\": [%d,%d,%d,%d,%d],\n",
         rt_outputs[0], rt_outputs[1], rt_outputs[2], rt_outputs[3], rt_outputs[4]);
  printf("    \"rt_capture\": [%d,%d,%d,%d,%d],\n", cap_m0, cap_u0, cap_m1, static_cast<int>(cap_st), cap_end);
  printf("    \"rt_callback\": [%d,%d,%d,%d,%d,%d,%d],\n",
         cb_out[0], cb_out[1], cb_out[2], cb_out[3], cb_out[4], cb_out[5], cb_out[6]);
  printf("    \"cu_codes\": [%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d],\n",
         cu_codes[0], cu_codes[1], cu_codes[2], cu_codes[3], cu_codes[4], cu_codes[5], cu_codes[6],
         cu_codes[7], cu_codes[8], cu_codes[9], cu_codes[10], cu_codes[11], cu_codes[12], cu_codes[13]);
  printf("    \"cu_outputs\": [%d,%d,%d,%d,%d],\n",
         cu_outputs[0], cu_outputs[1], cu_outputs[2], cu_outputs[3], cu_outputs[4]);
  printf("    \"cu_proc13000\": [%d,%d,%d,%d,%d,%d,%d]\n",
         gproc[0], gproc[1], gproc[2], gproc[3], gproc[4], gproc[5], gproc[6]);
  printf("  },\n");
  printf("  \"logical_endpoint_layout\": {\n");
  printf("    \"sizes\": [%zu,%zu,%zu]\n",
         sizeof(CUlogicalEndpointId), sizeof(CUlogicalEndpointFabricHandle), sizeof(CUlogicalEndpointProp));
  printf("  }\n");
  printf("}\n");
  return 0;
}

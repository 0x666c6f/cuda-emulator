// SPDX-License-Identifier: Apache-2.0
// Calls in a kernel that the emulator refuses: one for each number
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

__global__ void plain(int* p) { *p = 5; }
__global__ void call(char* m, int which, cudaStream_t of_host) {
  cudaStream_t t;
  cudaEvent_t ev;
  int n;
  switch (which) {
    case 0: cudaMemsetAsync(m, 3, 8, nullptr); break;
    case 1: cudaMemset2DAsync(m, 8, 1, 4, 2, nullptr); break;
    case 2: cudaMemcpyAsync(m + 8, m, 8, cudaMemcpyDeviceToDevice, of_host); break;
    case 3: cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking), cudaStreamDestroy(t), cudaMemsetAsync(m, 0, 8, t); break;
    case 4: cudaStreamDestroy(of_host); break;
    case 5: cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), cudaEventDestroy(ev), cudaStreamWaitEvent(nullptr, ev, 0); break;
    case 6: cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), cudaEventRecordWithFlags(ev, nullptr, 0); break;
    case 7: cudaOccupancyMaxActiveBlocksPerMultiprocessor(nullptr, plain, 64, 0); break;
    case 8: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (void (*)(int*))nullptr, 64, 0); break;
    case 9: {
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcArray = (cudaArray_t)m, p.kind = cudaMemcpyDeviceToDevice, p.extent.width = p.extent.height = p.extent.depth = 1;
      cudaMemcpy3DAsync(&p, nullptr);
    } break;
  }
}
int main(int, char** given) {
  char* m;
  cudaStream_t t;
  cudaMalloc(&m, 64);
  cudaStreamCreate(&t);
  call<<<1, 1>>>(m, atoi(given[1]), t);
  return cudaDeviceSynchronize();
}

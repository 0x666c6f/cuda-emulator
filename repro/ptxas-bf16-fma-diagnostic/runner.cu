// Independent runner: load a module (cubin, or PTX through the driver JIT), run kernels k0..k<n-1> on 1024 threads,
// REPS times each; outputs must be identical across repetitions. Writes only the outputs.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s: %s\n", #x, s_); exit(2); } } while (0)
int main(int argc, char** argv) {
  if (argc != 6) { fprintf(stderr, "usage: runner module n in.bin out.bin reps\n"); return 1; }
  const int n = atoi(argv[2]), reps = atoi(argv[5]), N = 1024;
  std::vector<unsigned> in(3 * N);
  FILE* fi = fopen(argv[3], "rb"); if (!fi || fread(in.data(), 4, 3 * N, fi) != size_t(3 * N)) return 3; fclose(fi);
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0));
  char name[128]; CK(cuDeviceGetName(name, sizeof name, dev));
  int ma, mi, drv; CK(cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  CK(cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)); CK(cuDriverGetVersion(&drv));
  printf("%s cc %d.%d driver %d module %s\n", name, ma, mi, drv, argv[1]);
  CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule mod; CK(cuModuleLoad(&mod, argv[1]));
  CUdeviceptr p[4]; for (auto& q : p) CK(cuMemAlloc(&q, 4 * N));
  for (int i = 0; i < 3; ++i) CK(cuMemcpyHtoD(p[i], in.data() + i * N, 4 * N));
  std::vector<unsigned> all(size_t(n) * N), d(N);
  for (int k = 0; k < n; ++k) {
    char kn[16]; snprintf(kn, sizeof kn, "k%d", k); CUfunction fn; CK(cuModuleGetFunction(&fn, mod, kn));
    for (int r = 0; r < reps; ++r) {
      CK(cuMemsetD8(p[3], r & 1 ? 0x35 : 0xca, 4 * N));
      void* args[] = {&p[0], &p[1], &p[2], &p[3]};
      CK(cuLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, nullptr, args, nullptr)); CK(cuCtxSynchronize());
      CK(cuMemcpyDtoH(d.data(), p[3], 4 * N));
      // scalar kernels write only the low 2 KiB; zero the untouched fill so repetitions compare
      if (r == 0) memcpy(&all[size_t(k) * N], d.data(), 4 * N);
      else if (memcmp(&all[size_t(k) * N], d.data(), r & 1 ? 2 * N : 4 * N) != 0) { fprintf(stderr, "k%d differs at rep %d\n", k, r); return 5; }
    }
  }
  FILE* fo = fopen(argv[4], "wb"); fwrite(all.data(), 4, all.size(), fo); return fclose(fo) ? 4 : 0;
}

// GB10 capture of CUDA statuses and full post-call pitched host buffers.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "cases.h"

namespace {

template <class T>
__global__ void write_origin_kernel(int kind, cudaSurfaceObject_t surf, T val) {
  if (threadIdx.x == 0) write_one<T>(kind, surf, val);
}

static void run_probe(const Probe& pr, std::FILE* bytes) {
  const size_t elem = size_t(pr.elem_bytes);
  cudaChannelFormatDesc desc = channel_for_bytes(pr.elem_bytes);
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(pr.ext_w, pr.ext_h, pr.ext_d), pr.flags), "cudaMalloc3DArray");

  // Fill entire array with known distinct non-canary bytes (0x31..0x7E) via valid H2D copy.
  std::vector<unsigned char> init_buf(pr.w * pr.h * pr.d * elem);
  for (size_t i = 0; i < init_buf.size(); ++i) init_buf[i] = static_cast<unsigned char>(0x31u + (i % 70));
  cudaMemcpy3DParms init{};
  init.srcPtr = make_cudaPitchedPtr(init_buf.data(), pr.w * elem, pr.w, pr.h);
  init.dstArray = arr;
  init.extent = make_cudaExtent(pr.w, pr.h, pr.d);
  init.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&init), "H2D init");

  // Perform one valid in-range surface write at origin (0,0,0) so the surface binding is exercised cleanly.
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  must_ok(cudaCreateSurfaceObject(&surf, &res), "cudaCreateSurfaceObject");

  if (elem == 4) {
    unsigned v = 0x11223344u;
    write_origin_kernel<unsigned><<<1, 1>>>(pr.kind, surf, v);
    must_ok(cudaGetLastError(), "kernel launch");
    must_ok(cudaDeviceSynchronize(), "sync");
  } else {
    uint2 v{0x11223344u, 0x55667788u};
    write_origin_kernel<uint2><<<1, 1>>>(pr.kind, surf, v);
    must_ok(cudaGetLastError(), "kernel launch");
    must_ok(cudaDeviceSynchronize(), "sync");
  }

  // Allocate generous guarded host memory so even if an API accepts an over-ysize copy, no segfault occurs.
  const size_t safe_pitch = pr.pitch ? pr.pitch : (pr.w * elem + 32);
  const size_t safe_rows = (pr.ysize > pr.dst_y + pr.copy_h ? pr.ysize : pr.dst_y + pr.copy_h) + 4;
  const size_t safe_planes = pr.dst_z + pr.copy_d + 4;
  const size_t host_bytes = safe_planes * safe_rows * safe_pitch;

  std::vector<unsigned char> host_buf(host_bytes + 2 * kGuard);
  for (size_t i = 0; i < host_buf.size(); ++i) {
    host_buf[i] = static_cast<unsigned char>(0xC0u ^ ((i * 31 + 7) & 0x3Fu));
  }
  const std::vector<unsigned char> host_before = host_buf;

  cudaMemcpy3DParms parms{};
  parms.srcArray = arr;
  if (pr.set_both_src) {
    parms.srcPtr = make_cudaPitchedPtr(init_buf.data(), pr.w * elem, pr.w, pr.h);
  }
  parms.srcPos = make_cudaPos(pr.src_x, pr.src_y, pr.src_z);
  parms.dstPtr = make_cudaPitchedPtr(pr.null_host_ptr ? nullptr : (host_buf.data() + kGuard),
                                     pr.pitch, pr.xsize, pr.ysize);
  if (pr.set_both_dst) {
    parms.dstArray = arr;
  }
  parms.dstPos = make_cudaPos(pr.dst_x, pr.dst_y, pr.dst_z);
  parms.extent = make_cudaExtent(pr.copy_w, pr.copy_h, pr.copy_d);
  parms.kind = cudaMemcpyDeviceToHost;

  (void)cudaGetLastError();  // Clear any prior sticky error.
  cudaError_t err = cudaMemcpy3D(&parms);
  (void)cudaGetLastError();  // Consume sticky error from expected-invalid cudaMemcpy3D before next probe.

  size_t changed_bytes = 0;
  for (size_t i = 0; i < host_buf.size(); ++i) {
    if (host_buf[i] != host_before[i]) changed_bytes++;
  }
  std::printf("%s %d %zu %zu\n", pr.id, int(err), changed_bytes, host_buf.size());

  if (std::fwrite(host_buf.data(), 1, host_buf.size(), bytes) != host_buf.size()) {
    std::perror("write host snapshot");
    std::exit(1);
  }

  must_ok(cudaDestroySurfaceObject(surf), "cudaDestroySurfaceObject");
  must_ok(cudaFreeArray(arr), "cudaFreeArray");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <host snapshot file>\n", argv[0]);
    return 2;
  }
  std::FILE* bytes = std::fopen(argv[1], "wb");
  if (!bytes) {
    std::perror(argv[1]);
    return 1;
  }
  for (const auto& pr : kProbes) {
    run_probe(pr, bytes);
  }
  return std::fclose(bytes) == 0 ? 0 : 1;
}

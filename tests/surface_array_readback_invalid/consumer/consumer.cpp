// Installed-package replay of the GB10 pitched readback cases.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "cuda_runtime_api.h"
#include "texture_types.h"
#include "../cases.h"

namespace {

static void run_readback_probe(const Probe& pr, std::FILE* bytes) {
  const size_t elem = size_t(pr.elem_bytes);
  cudaChannelFormatDesc desc = channel_for_bytes(pr.elem_bytes);
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(pr.ext_w, pr.ext_h, pr.ext_d), pr.flags), "malloc");

  const size_t array_bytes = pr.w * pr.h * pr.d * elem;
  std::vector<unsigned char> init_buf(array_bytes);
  for (size_t i = 0; i < array_bytes; ++i) init_buf[i] = static_cast<unsigned char>(0x31u + (i % 70));

  // The installed emulator surface wraps the staging bytes. Upload them to the
  // public array after the origin write used by the GB10 probe.
  emu::Surface surf(pr.kind, init_buf.data(), init_buf.size(), pr.elem_bytes,
                    int(pr.w), int(pr.h), int(pr.d));
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (elem == 4) {
      write_one(pr.kind, surf.object(), 0x11223344u);
    } else {
      write_one(pr.kind, surf.object(), uint2{0x11223344u, 0x55667788u});
    }
  });

  cudaMemcpy3DParms init{};
  init.srcPtr = make_cudaPitchedPtr(init_buf.data(), pr.w * elem, pr.w, pr.h);
  init.dstArray = arr;
  init.extent = make_cudaExtent(pr.w, pr.h, pr.d);
  init.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&init), "H2D init");

  const size_t safe_pitch = pr.pitch ? pr.pitch : (pr.w * elem + 32);
  const size_t safe_rows = (pr.ysize > pr.dst_y + pr.copy_h ? pr.ysize : pr.dst_y + pr.copy_h) + 4;
  const size_t safe_planes = pr.dst_z + pr.copy_d + 4;
  std::vector<unsigned char> host_buf(safe_planes * safe_rows * safe_pitch + 2 * kGuard);
  for (size_t i = 0; i < host_buf.size(); ++i) {
    host_buf[i] = static_cast<unsigned char>(0xC0u ^ ((i * 31 + 7) & 0x3Fu));
  }
  const std::vector<unsigned char> host_before = host_buf;

  cudaMemcpy3DParms parms{};
  parms.srcArray = arr;
  if (pr.set_both_src) parms.srcPtr = make_cudaPitchedPtr(init_buf.data(), pr.w * elem, pr.w, pr.h);
  parms.srcPos = make_cudaPos(pr.src_x, pr.src_y, pr.src_z);
  parms.dstPtr = make_cudaPitchedPtr(pr.null_host_ptr ? nullptr : (host_buf.data() + kGuard),
                                     pr.pitch, pr.xsize, pr.ysize);
  if (pr.set_both_dst) parms.dstArray = arr;
  parms.dstPos = make_cudaPos(pr.dst_x, pr.dst_y, pr.dst_z);
  parms.extent = make_cudaExtent(pr.copy_w, pr.copy_h, pr.copy_d);
  parms.kind = cudaMemcpyDeviceToHost;
  cudaError_t err = cudaMemcpy3D(&parms);

#ifdef FAULT_WRITE_ON_REJECT
  if (err != cudaSuccess) host_buf[kGuard] ^= 0x01u;
#endif

  size_t host_changed = 0;
  for (size_t i = 0; i < host_buf.size(); ++i) {
    if (host_buf[i] != host_before[i]) host_changed++;
  }

  std::printf("%s %d %zu %zu\n", pr.id, int(err), host_changed, host_buf.size());
  if (std::fwrite(host_buf.data(), 1, host_buf.size(), bytes) != host_buf.size()) {
    std::perror("write host snapshot");
    std::exit(1);
  }
  must_ok(cudaFreeArray(arr), "free");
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
  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  for (const auto& pr : kProbes) {
    run_readback_probe(pr, bytes);
  }
  return std::fclose(bytes) == 0 ? 0 : 1;
}

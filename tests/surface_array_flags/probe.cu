// Bounded GB10 (sm_121a) CUDA 13.5 contract matrix probe for surface-capable array flags
// and representative scalar/vector channel descriptors, plus allocations without
// cudaArraySurfaceLoadStore and invalid channel descriptors.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "consumer/matrix.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <out_matrix.txt>\n", argv[0]);
    return 2;
  }
  FILE* out = std::fopen(argv[1], "w");
  if (!out) return 3;

  for (size_t i = 0; i < surf_matrix::kNumCases; ++i) {
    const auto& c = surf_matrix::kCases[i];
    cudaChannelFormatDesc desc = cudaCreateChannelDesc(
        c.x, c.y, c.z, c.w, static_cast<cudaChannelFormatKind>(c.kind));
    cudaExtent ext = make_cudaExtent(c.ext_w, c.ext_h, c.ext_d);

    cudaArray_t arr = nullptr;
    cudaError_t err_alloc = cudaMalloc3DArray(&arr, &desc, ext, c.flags);
    (void)cudaGetLastError();

    int err_info = -1, ix = -1, iy = -1, iz = -1, iw = -1, ik = -1;
    size_t iew = 0, ieh = 0, ied = 0;
    unsigned int iflags = 0;
    int err_create = -1, surf_nz = 0, err_desc = -1, res_type = -1, arr_match = 0, err_destroy = -1;

    if (err_alloc == cudaSuccess && arr != nullptr) {
      cudaChannelFormatDesc idesc{};
      cudaExtent iext{};
      err_info = int(cudaArrayGetInfo(&idesc, &iext, &iflags, arr));
      (void)cudaGetLastError();
      if (err_info == int(cudaSuccess)) {
        ix = idesc.x; iy = idesc.y; iz = idesc.z; iw = idesc.w; ik = int(idesc.f);
        iew = iext.width; ieh = iext.height; ied = iext.depth;
      }

      cudaResourceDesc rdesc{};
      rdesc.resType = cudaResourceTypeArray;
      rdesc.res.array.array = arr;
      cudaSurfaceObject_t surf = 0;
      err_create = int(cudaCreateSurfaceObject(&surf, &rdesc));
      (void)cudaGetLastError();
      surf_nz = (surf != 0) ? 1 : 0;

      if (err_create == int(cudaSuccess) && surf != 0) {
        cudaResourceDesc odesc{};
        std::memset(&odesc, 0xA5, sizeof(odesc));
        err_desc = int(cudaGetSurfaceObjectResourceDesc(&odesc, surf));
        (void)cudaGetLastError();
        if (err_desc == int(cudaSuccess)) {
          res_type = int(odesc.resType);
          arr_match = (odesc.res.array.array == arr) ? 1 : 0;
        }
        err_destroy = int(cudaDestroySurfaceObject(surf));
        (void)cudaGetLastError();
      }
      (void)cudaFreeArray(arr);
      (void)cudaGetLastError();
    }

    std::fprintf(out,
                 "%s alloc=%d info=%d ch=%d,%d,%d,%d,%d ext=%zu,%zu,%zu flags=0x%x "
                 "create=%d surf_nz=%d desc=%d resType=%d arr_match=%d destroy=%d\n",
                 c.name, int(err_alloc), err_info, ix, iy, iz, iw, ik,
                 iew, ieh, ied, iflags,
                 err_create, surf_nz, err_desc, res_type, arr_match, err_destroy);
  }
  std::fclose(out);
  return 0;
}

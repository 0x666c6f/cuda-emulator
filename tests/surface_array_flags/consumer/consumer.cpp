// Standalone installed-consumer reference for GB10 job 534 on current main.
// Calls REAL installed public cudaMalloc3DArray / cudaFreeArray / cudaCreateChannelDesc /
// make_cudaExtent from cuda_emulator::cuda_emulator, paired with a test-local adapter for
// cudaArrayGetInfo / cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
// cudaDestroySurfaceObject (leaving production semantics untouched).
//
// The 8 flagless (nosurf_*) allocations are kept strictly to create, query, and destroy only
// (no surface reads/writes) and reported separately from the 33 agreed rows.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "api.h"
#include "cuda_runtime_api.h"
#include "surface_types.h"
#include "texture_types.h"
#include "matrix.h"

namespace {

struct ArrayInfo {
  cudaChannelFormatDesc desc;
  cudaExtent ext;
  unsigned int flags;
};

struct SurfHandle {
  cudaArray_t arr;
};

std::unordered_map<cudaArray_t, ArrayInfo>& info_map() {
  static std::unordered_map<cudaArray_t, ArrayInfo> m;
  return m;
}

std::unordered_map<cudaSurfaceObject_t, SurfHandle>& handle_map() {
  static std::unordered_map<cudaSurfaceObject_t, SurfHandle> m;
  return m;
}

cudaSurfaceObject_t next_id() {
  static cudaSurfaceObject_t id = 1;
  return id++;
}

cudaError_t local_array_get_info(cudaChannelFormatDesc* desc, cudaExtent* ext,
                                 unsigned int* flags, cudaArray_t arr) {
  auto it = info_map().find(arr);
  if (it == info_map().end()) return cudaErrorInvalidValue;
  *desc = it->second.desc;
#ifdef FAULT_BAD_CHANNEL
  if (desc->x == 8 && desc->y == 0 && desc->f == cudaChannelFormatKindSigned) desc->x = 16;
#endif
  *ext = it->second.ext;
  *flags = it->second.flags;
  return cudaSuccess;
}

cudaError_t local_create_surface_object(cudaSurfaceObject_t* out, const cudaResourceDesc* res,
                                        bool strict_documented_contract) {
  if (!out || !res || res->resType != cudaResourceTypeArray || !res->res.array.array) {
    return cudaErrorInvalidValue;
  }
  auto it = info_map().find(res->res.array.array);
  if (it == info_map().end()) return cudaErrorInvalidResourceHandle;
  if (strict_documented_contract && (it->second.flags & surf_matrix::kSurf) == 0) {
    return cudaErrorInvalidValue;
  }
  cudaSurfaceObject_t id = next_id();
  handle_map()[id] = SurfHandle{res->res.array.array};
  *out = id;
  return cudaSuccess;
}

cudaError_t local_get_surface_desc(cudaResourceDesc* out, cudaSurfaceObject_t surf) {
  if (!out) return cudaErrorInvalidValue;
  auto it = handle_map().find(surf);
  if (it == handle_map().end()) return cudaErrorInvalidResourceHandle;
  std::memset(out, 0, sizeof(*out));
  out->resType = cudaResourceTypeArray;
#ifdef FAULT_BAD_DESC
  out->res.array.array = nullptr;
#else
  out->res.array.array = it->second.arr;
#endif
  return cudaSuccess;
}

cudaError_t local_destroy_surface_object(cudaSurfaceObject_t surf) {
  if (surf == 0) return cudaSuccess;
  auto it = handle_map().find(surf);
  if (it == handle_map().end()) return cudaErrorInvalidResourceHandle;
  handle_map().erase(it);
  return cudaSuccess;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <agreed_out.txt> <flagless_out.txt>\n", argv[0]);
    return 2;
  }
  emu::require_build();
  FILE* agreed_f = std::fopen(argv[1], "w");
  FILE* flagless_f = std::fopen(argv[2], "w");
  if (!agreed_f || !flagless_f) return 3;

  for (size_t i = 0; i < surf_matrix::kNumCases; ++i) {
    const auto& c = surf_matrix::kCases[i];
    const bool is_flagless = (std::strncmp(c.name, "nosurf_", 7) == 0);

    cudaChannelFormatDesc desc = cudaCreateChannelDesc(
        c.x, c.y, c.z, c.w, static_cast<cudaChannelFormatKind>(c.kind));
    cudaExtent ext = make_cudaExtent(c.ext_w, c.ext_h, c.ext_d);

    // Call REAL installed public cudaMalloc3DArray from cuda_emulator::cuda_emulator.
    cudaArray_t arr = nullptr;
    cudaError_t err_alloc = cudaMalloc3DArray(&arr, &desc, ext, c.flags);
#ifdef FAULT_BAD_STATUS
    if (err_alloc != cudaSuccess) err_alloc = cudaErrorInvalidValue;
#endif

    int err_info = -1, ix = -1, iy = -1, iz = -1, iw = -1, ik = -1;
    size_t iew = 0, ieh = 0, ied = 0;
    unsigned int iflags = 0;
    int err_create = -1, surf_nz = 0, err_desc = -1, res_type = -1, arr_match = 0, err_destroy = -1;
    int doc_create = -1;

    if (err_alloc == cudaSuccess && arr != nullptr) {
      info_map()[arr] = ArrayInfo{desc, ext, c.flags};

      cudaChannelFormatDesc idesc{};
      cudaExtent iext{};
      err_info = int(local_array_get_info(&idesc, &iext, &iflags, arr));
      if (err_info == int(cudaSuccess)) {
        ix = idesc.x; iy = idesc.y; iz = idesc.z; iw = idesc.w; ik = int(idesc.f);
        iew = iext.width; ieh = iext.height; ied = iext.depth;
      }

      cudaResourceDesc rdesc{};
      rdesc.resType = cudaResourceTypeArray;
      rdesc.res.array.array = arr;

      if (is_flagless) {
        // Keep flagless cases strictly to create, query, and destroy only (no surface reads/writes).
        // Record BOTH documented CUDA 13.5 contract (strict) and GB10 observed create/query/destroy.
        cudaSurfaceObject_t doc_surf = 0;
        doc_create = int(local_create_surface_object(&doc_surf, &rdesc, /*strict=*/true));

        cudaSurfaceObject_t surf = 0;
        err_create = int(local_create_surface_object(&surf, &rdesc, /*strict=*/false));
        surf_nz = (surf != 0) ? 1 : 0;
        if (err_create == int(cudaSuccess) && surf != 0) {
          cudaResourceDesc odesc{};
          std::memset(&odesc, 0xA5, sizeof(odesc));
          err_desc = int(local_get_surface_desc(&odesc, surf));
          if (err_desc == int(cudaSuccess)) {
            res_type = int(odesc.resType);
            arr_match = (odesc.res.array.array == arr) ? 1 : 0;
          }
          err_destroy = int(local_destroy_surface_object(surf));
        }
      } else {
        cudaSurfaceObject_t surf = 0;
        err_create = int(local_create_surface_object(&surf, &rdesc, /*strict=*/true));
        surf_nz = (surf != 0) ? 1 : 0;
        if (err_create == int(cudaSuccess) && surf != 0) {
          cudaResourceDesc odesc{};
          std::memset(&odesc, 0xA5, sizeof(odesc));
          err_desc = int(local_get_surface_desc(&odesc, surf));
          if (err_desc == int(cudaSuccess)) {
            res_type = int(odesc.resType);
            arr_match = (odesc.res.array.array == arr) ? 1 : 0;
          }
          err_destroy = int(local_destroy_surface_object(surf));
        }
      }

      info_map().erase(arr);
      (void)cudaFreeArray(arr);
    }

    if (is_flagless) {
      std::fprintf(flagless_f,
                   "%s alloc=%d info=%d ch=%d,%d,%d,%d,%d ext=%zu,%zu,%zu flags=0x%x "
                   "create=%d surf_nz=%d desc=%d resType=%d arr_match=%d destroy=%d | doc_create=%d\n",
                   c.name, int(err_alloc), err_info, ix, iy, iz, iw, ik,
                   iew, ieh, ied, iflags,
                   err_create, surf_nz, err_desc, res_type, arr_match, err_destroy, doc_create);
    } else {
      std::fprintf(agreed_f,
                   "%s alloc=%d info=%d ch=%d,%d,%d,%d,%d ext=%zu,%zu,%zu flags=0x%x "
                   "create=%d surf_nz=%d desc=%d resType=%d arr_match=%d destroy=%d\n",
                   c.name, int(err_alloc), err_info, ix, iy, iz, iw, ik,
                   iew, ieh, ied, iflags,
                   err_create, surf_nz, err_desc, res_type, arr_match, err_destroy);
    }
  }
  std::fclose(agreed_f);
  std::fclose(flagless_f);
  return 0;
}

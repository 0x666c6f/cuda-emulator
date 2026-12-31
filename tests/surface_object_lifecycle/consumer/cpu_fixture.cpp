// Standalone CPU contract fixture for CUDA 13.5 surface-object lifecycle on valid arrays.
// Links installed cuda_emulator::cuda_emulator (emu::Surface, surf*read, surf*write, emu::run_grid,
// public cudaMalloc3DArray / cudaMemcpy3D / cudaFreeArray) plus a local test-only surface-object
// lifecycle adapter for cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
// cudaDestroySurfaceObject (not yet on main).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "cuda_runtime_api.h"
#include "texture_types.h"
#include "cases.h"

namespace {

// Local test-only lifecycle adapter bridging public cudaArray_t (via public D2H/H2D cudaMemcpy3D
// staging) and public emu::Surface until Lane 6/8/9 runtime surface-object APIs land on main.
struct LocalArrayMeta {
  int kind;
  size_t w, h, d, elem;
};

struct LocalSurfaceBinding {
  cudaArray_t arr;
  LocalArrayMeta meta;
  std::vector<unsigned char> staged;
  std::unique_ptr<emu::Surface> surface;
};

std::unordered_map<cudaArray_t, LocalArrayMeta>& array_meta_map() {
  static std::unordered_map<cudaArray_t, LocalArrayMeta> m;
  return m;
}

std::unordered_map<cudaSurfaceObject_t, std::unique_ptr<LocalSurfaceBinding>>& surf_map() {
  static std::unordered_map<cudaSurfaceObject_t, std::unique_ptr<LocalSurfaceBinding>> m;
  return m;
}

cudaError_t local_create_surface_object(cudaSurfaceObject_t* out, const cudaResourceDesc* desc) {
  if (!out || !desc || desc->resType != cudaResourceTypeArray || !desc->res.array.array) {
    return cudaErrorInvalidValue;
  }
  auto it = array_meta_map().find(desc->res.array.array);
  if (it == array_meta_map().end()) return cudaErrorInvalidResourceHandle;

  auto b = std::make_unique<LocalSurfaceBinding>();
  b->arr = desc->res.array.array;
  b->meta = it->second;
  b->staged.assign(b->meta.w * b->meta.h * b->meta.d * b->meta.elem, 0);

  cudaMemcpy3DParms d2h{};
  d2h.srcArray = b->arr;
  d2h.dstPtr = make_cudaPitchedPtr(b->staged.data(), b->meta.w * b->meta.elem, b->meta.w, b->meta.h);
  d2h.extent = make_cudaExtent(b->meta.w, b->meta.h, b->meta.d);
  d2h.kind = cudaMemcpyDeviceToHost;
  cudaError_t err = cudaMemcpy3D(&d2h);
  if (err != cudaSuccess) return err;

  b->surface = std::make_unique<emu::Surface>(
      b->meta.kind, b->staged.data(), b->staged.size(),
      int(b->meta.elem), int(b->meta.w), int(b->meta.h), int(b->meta.d));
  const cudaSurfaceObject_t id = b->surface->object();
  surf_map()[id] = std::move(b);
  *out = id;
  return cudaSuccess;
}

cudaError_t local_get_surface_desc(cudaResourceDesc* out, cudaSurfaceObject_t surf) {
  if (!out) return cudaErrorInvalidValue;
  auto it = surf_map().find(surf);
  if (it == surf_map().end()) return cudaErrorInvalidResourceHandle;
  std::memset(out, 0, sizeof(*out));
  out->resType = cudaResourceTypeArray;
#ifdef FAULT_BAD_DESC
  out->res.array.array = nullptr;
#else
  out->res.array.array = it->second->arr;
#endif
  return cudaSuccess;
}

cudaError_t local_destroy_surface_object(cudaSurfaceObject_t surf) {
  if (surf == 0) return cudaSuccess;
  auto it = surf_map().find(surf);
  if (it == surf_map().end()) return cudaErrorInvalidResourceHandle;

  // Flush any surface writes back into the public cudaArray_t before destroying the handle.
  LocalSurfaceBinding& b = *it->second;
  cudaMemcpy3DParms h2d{};
  h2d.srcPtr = make_cudaPitchedPtr(b.staged.data(), b.meta.w * b.meta.elem, b.meta.w, b.meta.h);
  h2d.dstArray = b.arr;
  h2d.extent = make_cudaExtent(b.meta.w, b.meta.h, b.meta.d);
  h2d.kind = cudaMemcpyHostToDevice;
  cudaError_t err = cudaMemcpy3D(&h2d);
  surf_map().erase(it);
  return err;
}

static void must_ok(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %d at %s\n", int(err), what);
    std::exit(1);
  }
}

static cudaChannelFormatDesc channel_for_bytes(int bytes) {
  switch (bytes) {
    case 1: return cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned);
    case 2: return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindUnsigned);
    case 4: return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
    case 8: return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindUnsigned);
    case 16: return cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
    default: std::exit(2);
  }
}

template <class T>
void write_cell(int kind, cudaSurfaceObject_t s, int x_bytes, int y, int z, T val) {
  switch (kind) {
    case cudaSurfaceType1D: surf1Dwrite(val, s, x_bytes, cudaBoundaryModeTrap); break;
    case cudaSurfaceType2D: surf2Dwrite(val, s, x_bytes, y, cudaBoundaryModeTrap); break;
    case cudaSurfaceType3D: surf3Dwrite(val, s, x_bytes, y, z, cudaBoundaryModeTrap); break;
    case cudaSurfaceType1DLayered: surf1DLayeredwrite(val, s, x_bytes, z, cudaBoundaryModeTrap); break;
    case cudaSurfaceType2DLayered: surf2DLayeredwrite(val, s, x_bytes, y, z, cudaBoundaryModeTrap); break;
    case cudaSurfaceTypeCubemap: surfCubemapwrite(val, s, x_bytes, y, z, cudaBoundaryModeTrap); break;
    case cudaSurfaceTypeCubemapLayered: surfCubemapLayeredwrite(val, s, x_bytes, y, z, cudaBoundaryModeTrap); break;
    default: break;
  }
}

template <class T>
T read_cell(int kind, cudaSurfaceObject_t s, int x_bytes, int y, int z) {
  switch (kind) {
    case cudaSurfaceType1D: return surf1Dread<T>(s, x_bytes, cudaBoundaryModeTrap);
    case cudaSurfaceType2D: return surf2Dread<T>(s, x_bytes, y, cudaBoundaryModeTrap);
    case cudaSurfaceType3D: return surf3Dread<T>(s, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceType1DLayered: return surf1DLayeredread<T>(s, x_bytes, z, cudaBoundaryModeTrap);
    case cudaSurfaceType2DLayered: return surf2DLayeredread<T>(s, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceTypeCubemap: return surfCubemapread<T>(s, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceTypeCubemapLayered: return surfCubemapLayeredread<T>(s, x_bytes, y, z, cudaBoundaryModeTrap);
    default: return T{};
  }
}

template <class T>
static void run_case(const surf_lifecycle::LayoutCase& c, FILE* sf, FILE* bf) {
  constexpr size_t elem = sizeof(T);
  const size_t total = c.w * c.h * c.d;
  const size_t nbytes = total * elem;

  cudaChannelFormatDesc desc = channel_for_bytes(int(elem));
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(c.ext_w, c.ext_h, c.ext_d), c.flags),
          "cudaMalloc3DArray");
  array_meta_map()[arr] = LocalArrayMeta{c.kind, c.w, c.h, c.d, elem};

  std::vector<unsigned char> bg(nbytes);
  for (size_t z = 0; z < c.d; ++z)
    for (size_t y = 0; y < c.h; ++y)
      for (size_t x = 0; x < c.w; ++x)
        for (size_t b = 0; b < elem; ++b)
          bg[((z * c.h + y) * c.w + x) * elem + b] = surf_lifecycle::bg_byte(x, y, z, b);

  cudaMemcpy3DParms h2d{};
  h2d.srcPtr = make_cudaPitchedPtr(bg.data(), c.w * elem, c.w, c.h);
  h2d.dstArray = arr;
  h2d.extent = make_cudaExtent(c.w, c.h, c.d);
  h2d.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&h2d), "H2D bg init");

  // 1. Create surface object.
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  cudaError_t err_create = local_create_surface_object(&surf, &res);

  // 2. Resource descriptor round-trip (pre-filled with sentinel 0xA5).
  cudaResourceDesc out_desc{};
  std::memset(&out_desc, 0xA5, sizeof(out_desc));
  cudaError_t err_desc = local_get_surface_desc(&out_desc, surf);
  const int desc_match = (out_desc.resType == cudaResourceTypeArray && out_desc.res.array.array == arr) ? 1 : 0;

  // 3. Defined surface write + read.
  std::vector<T> read1_vals(total);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (size_t z = 0; z < c.wd; ++z) {
      for (size_t y = 0; y < c.wh; ++y) {
        for (size_t x = 0; x < c.ww; ++x) {
          const size_t ax = c.wx0 + x, ay = c.wy0 + y, az = c.wz0 + z;
          unsigned char raw[16]{};
          for (size_t b = 0; b < elem; ++b) raw[b] = surf_lifecycle::write_byte(ax, ay, az, b);
#ifdef FAULT_BAD_WRITE
          if (x == 0 && y == 0 && z == 0) raw[0] ^= 0x01u;
#endif
          T val{};
          std::memcpy(&val, raw, elem);
          write_cell<T>(c.kind, surf, int(ax * elem), int(ay), int(az), val);
        }
      }
    }
    size_t idx = 0;
    for (size_t z = 0; z < c.d; ++z)
      for (size_t y = 0; y < c.h; ++y)
        for (size_t x = 0; x < c.w; ++x)
          read1_vals[idx++] = read_cell<T>(c.kind, surf, int(x * elem), int(y), int(z));
  });
  std::vector<unsigned char> read1(nbytes);
  std::memcpy(read1.data(), read1_vals.data(), nbytes);

  // 4. Destroy surface object.
  cudaError_t err_destroy = local_destroy_surface_object(surf);

  // 5. Re-create on same array, verify round-trip and persistence of written data, then destroy.
  cudaSurfaceObject_t surf2 = 0;
  cudaError_t err_create2 = local_create_surface_object(&surf2, &res);
  cudaResourceDesc out_desc2{};
  std::memset(&out_desc2, 0x5A, sizeof(out_desc2));
  cudaError_t err_desc2 = local_get_surface_desc(&out_desc2, surf2);
  const int desc2_match = (out_desc2.resType == cudaResourceTypeArray && out_desc2.res.array.array == arr) ? 1 : 0;

  std::vector<T> read2_vals(total);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    size_t idx = 0;
    for (size_t z = 0; z < c.d; ++z)
      for (size_t y = 0; y < c.h; ++y)
        for (size_t x = 0; x < c.w; ++x)
          read2_vals[idx++] = read_cell<T>(c.kind, surf2, int(x * elem), int(y), int(z));
  });
  std::vector<unsigned char> read2(nbytes);
  std::memcpy(read2.data(), read2_vals.data(), nbytes);
  const int persist_match = (read1 == read2) ? 1 : 0;

  cudaError_t err_destroy2 = local_destroy_surface_object(surf2);

  // Verify independent expected bytes (updated subregion + untouched background neighbors).
#if !defined(FAULT_BAD_WRITE) && !defined(FAULT_BAD_DESC)
  for (size_t z = 0; z < c.d; ++z) {
    for (size_t y = 0; y < c.h; ++y) {
      for (size_t x = 0; x < c.w; ++x) {
        const bool in_sub = (x >= c.wx0 && x < c.wx0 + c.ww) &&
                            (y >= c.wy0 && y < c.wy0 + c.wh) &&
                            (z >= c.wz0 && z < c.wz0 + c.wd);
        const size_t off = ((z * c.h + y) * c.w + x) * elem;
        for (size_t b = 0; b < elem; ++b) {
          const unsigned char want = in_sub ? surf_lifecycle::write_byte(x, y, z, b)
                                            : surf_lifecycle::bg_byte(x, y, z, b);
          if (read1[off + b] != want) {
            std::fprintf(stderr, "%s/%zu: cell mismatch at (%zu,%zu,%zu) b=%zu\n", c.name, elem, x, y, z, b);
            std::exit(11);
          }
        }
      }
    }
  }
#endif

  std::fprintf(sf, "%s %zu %d %d %d %d %d %d %d %d %d %d %zu\n",
               c.name, elem,
               int(err_create), surf != 0 ? 1 : 0, int(err_desc), desc_match, int(err_destroy),
               int(err_create2), surf2 != 0 ? 1 : 0, int(err_desc2), desc2_match,
               int(err_destroy2) == 0 && persist_match ? 1 : 0, nbytes);
  if (std::fwrite(read1.data(), 1, nbytes, bf) != nbytes) std::exit(3);

  array_meta_map().erase(arr);
  must_ok(cudaFreeArray(arr), "cudaFreeArray");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  FILE* sf = std::fopen(argv[1], "w");
  FILE* bf = std::fopen(argv[2], "wb");
  if (!sf || !bf) return 3;
  for (const auto& c : surf_lifecycle::kCases) {
    run_case<unsigned char>(c, sf, bf);
    run_case<unsigned short>(c, sf, bf);
    run_case<unsigned>(c, sf, bf);
    run_case<uint2>(c, sf, bf);
    run_case<uint4>(c, sf, bf);
  }
  std::fclose(sf);
  std::fclose(bf);
  return 0;
}

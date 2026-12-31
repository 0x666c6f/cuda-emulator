// Bounded GB10 (sm_121a) CUDA 13.5 surface-object lifecycle probe for valid arrays.
// Covers cudaCreateSurfaceObject, cudaGetSurfaceObjectResourceDesc round-trip,
// defined surf*write + surf*read across all 7 layouts x 5 widths (35 cases),
// cudaDestroySurfaceObject, and re-create persistence on the same array.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "consumer/cases.h"

namespace {

static void must_ok(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %d (%s) at %s\n", int(err), cudaGetErrorString(err), what);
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
__device__ void write_cell(int kind, cudaSurfaceObject_t s, int x_bytes, int y, int z, T val) {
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
__device__ T read_cell(int kind, cudaSurfaceObject_t s, int x_bytes, int y, int z) {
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
__global__ void write_subregion_kernel(int kind, cudaSurfaceObject_t s,
                                       size_t wx0, size_t wy0, size_t wz0,
                                       size_t ww, size_t wh, size_t wd) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  constexpr size_t elem = sizeof(T);
  for (size_t z = 0; z < wd; ++z) {
    for (size_t y = 0; y < wh; ++y) {
      for (size_t x = 0; x < ww; ++x) {
        const size_t ax = wx0 + x, ay = wy0 + y, az = wz0 + z;
        unsigned char raw[16]{};
        for (size_t b = 0; b < elem; ++b) raw[b] = surf_lifecycle::write_byte(ax, ay, az, b);
        T val{};
        memcpy(&val, raw, elem);
        write_cell<T>(kind, s, int(ax * elem), int(ay), int(az), val);
      }
    }
  }
}

template <class T>
__global__ void read_all_kernel(int kind, cudaSurfaceObject_t s, size_t w, size_t h, size_t d, T* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  constexpr size_t elem = sizeof(T);
  size_t idx = 0;
  for (size_t z = 0; z < d; ++z)
    for (size_t y = 0; y < h; ++y)
      for (size_t x = 0; x < w; ++x)
        out[idx++] = read_cell<T>(kind, s, int(x * elem), int(y), int(z));
}

template <class T>
static void run_case(const surf_lifecycle::LayoutCase& c, FILE* sf, FILE* bf, FILE* pf) {
  constexpr size_t elem = sizeof(T);
  const size_t total = c.w * c.h * c.d;
  const size_t nbytes = total * elem;

  cudaChannelFormatDesc desc = channel_for_bytes(int(elem));
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(c.ext_w, c.ext_h, c.ext_d), c.flags),
          "cudaMalloc3DArray");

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
  cudaError_t err_create = cudaCreateSurfaceObject(&surf, &res);

  // 2. Resource descriptor round-trip (pre-filled with sentinel 0xA5).
  cudaResourceDesc out_desc{};
  std::memset(&out_desc, 0xA5, sizeof(out_desc));
  cudaError_t err_desc = cudaGetSurfaceObjectResourceDesc(&out_desc, surf);
  const int desc_match = (out_desc.resType == cudaResourceTypeArray && out_desc.res.array.array == arr) ? 1 : 0;
  if (pf) {
    const auto* raw = reinterpret_cast<const unsigned char*>(&out_desc);
    const size_t off_arr = offsetof(cudaResourceDesc, res);
    size_t gap_zero = 0, gap_sent = 0, tail_zero = 0, tail_sent = 0;
    for (size_t i = sizeof(out_desc.resType); i < off_arr; ++i) {
      if (raw[i] == 0) gap_zero++;
      else if (raw[i] == 0xA5) gap_sent++;
    }
    for (size_t i = off_arr + sizeof(out_desc.res.array.array); i < sizeof(out_desc); ++i) {
      if (raw[i] == 0) tail_zero++;
      else if (raw[i] == 0xA5) tail_sent++;
    }
    std::fprintf(pf, "%s %zu sizeof=%zu gap_zero=%zu gap_sent=%zu tail_zero=%zu tail_sent=%zu\n",
                 c.name, elem, sizeof(out_desc), gap_zero, gap_sent, tail_zero, tail_sent);
  }

  // 3. Defined surface write + read.
  T* d_out = nullptr;
  must_ok(cudaMalloc(&d_out, nbytes), "cudaMalloc d_out");
  write_subregion_kernel<T><<<1, 32>>>(c.kind, surf, c.wx0, c.wy0, c.wz0, c.ww, c.wh, c.wd);
  must_ok(cudaDeviceSynchronize(), "sync write");
  read_all_kernel<T><<<1, 32>>>(c.kind, surf, c.w, c.h, c.d, d_out);
  must_ok(cudaDeviceSynchronize(), "sync read 1");
  std::vector<unsigned char> read1(nbytes, 0);
  must_ok(cudaMemcpy(read1.data(), d_out, nbytes, cudaMemcpyDeviceToHost), "D2H read1");

  // 4. Destroy surface object.
  cudaError_t err_destroy = cudaDestroySurfaceObject(surf);

  // 5. Re-create on same array, verify round-trip and persistence of written data, then destroy.
  cudaSurfaceObject_t surf2 = 0;
  cudaError_t err_create2 = cudaCreateSurfaceObject(&surf2, &res);
  cudaResourceDesc out_desc2{};
  std::memset(&out_desc2, 0x5A, sizeof(out_desc2));
  cudaError_t err_desc2 = cudaGetSurfaceObjectResourceDesc(&out_desc2, surf2);
  const int desc2_match = (out_desc2.resType == cudaResourceTypeArray && out_desc2.res.array.array == arr) ? 1 : 0;

  read_all_kernel<T><<<1, 32>>>(c.kind, surf2, c.w, c.h, c.d, d_out);
  must_ok(cudaDeviceSynchronize(), "sync read 2");
  std::vector<unsigned char> read2(nbytes, 0);
  must_ok(cudaMemcpy(read2.data(), d_out, nbytes, cudaMemcpyDeviceToHost), "D2H read2");
  const int persist_match = (read1 == read2) ? 1 : 0;

  cudaError_t err_destroy2 = cudaDestroySurfaceObject(surf2);

  std::fprintf(sf, "%s %zu %d %d %d %d %d %d %d %d %d %d %zu\n",
               c.name, elem,
               int(err_create), surf != 0 ? 1 : 0, int(err_desc), desc_match, int(err_destroy),
               int(err_create2), surf2 != 0 ? 1 : 0, int(err_desc2), desc2_match,
               int(err_destroy2) == 0 && persist_match ? 1 : 0, nbytes);
  if (std::fwrite(read1.data(), 1, nbytes, bf) != nbytes) std::exit(3);

  must_ok(cudaFree(d_out), "cudaFree");
  must_ok(cudaFreeArray(arr), "cudaFreeArray");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr, "usage: %s <status.txt> <bytes.bin> [padding.txt]\n", argv[0]);
    return 2;
  }
  FILE* sf = std::fopen(argv[1], "w");
  FILE* bf = std::fopen(argv[2], "wb");
  FILE* pf = (argc == 4) ? std::fopen(argv[3], "w") : nullptr;
  if (!sf || !bf || (argc == 4 && !pf)) return 3;
  for (const auto& c : surf_lifecycle::kCases) {
    run_case<unsigned char>(c, sf, bf, pf);
    run_case<unsigned short>(c, sf, bf, pf);
    run_case<unsigned>(c, sf, bf, pf);
    run_case<uint2>(c, sf, bf, pf);
    run_case<uint4>(c, sf, bf, pf);
  }
  std::fclose(sf);
  std::fclose(bf);
  if (pf) std::fclose(pf);
  return 0;
}

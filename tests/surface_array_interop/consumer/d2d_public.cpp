// Isolated installed-package consumer replaying retained GB10 job 415 end to end on merged
// origin/main (c211be1, including #253 at 82fda82, #208, and #234) through PUBLIC
// cudaMalloc3DArray, cudaFreeArray, cudaMemcpy3D, emu::Surface, and BOTH surf*read forms
// (pointer-out and return-value via tests/surface/access.cu). Zero test-local array/copy adapters.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "cuda_runtime_api.h"
#include "texture_types.h"
#include "access.cu"

namespace {

struct D2DCase {
  const char* name;
  int kind;
  size_t s_ext_w, s_ext_h, s_ext_d;
  size_t d_ext_w, d_ext_h, d_ext_d;
  unsigned int flags;
  size_t sw, sh, sd;
  size_t dw, dh, dd;
  size_t sx, sy, sz;
  size_t dx, dy, dz;
  size_t cw, ch, cd;
};

constexpr D2DCase kCases[7] = {
    {"1D", cudaSurfaceType1D, 13, 0, 0, 11, 0, 0, cudaArraySurfaceLoadStore,
     13, 1, 1, 11, 1, 1, 4, 0, 0, 3, 0, 0, 5, 1, 1},
    {"2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 3, 4, 0, 2, 2, 0, 4, 3, 1},
    {"3D", cudaSurfaceType3D, 9, 8, 7, 7, 6, 5, cudaArraySurfaceLoadStore,
     9, 8, 7, 7, 6, 5, 3, 2, 3, 2, 1, 1, 3, 3, 2},
    {"1DLayered", cudaSurfaceType1DLayered, 15, 0, 8, 13, 0, 6, cudaArraySurfaceLoadStore | cudaArrayLayered,
     15, 1, 8, 13, 1, 6, 5, 0, 3, 4, 0, 2, 5, 1, 3},
    {"2DLayered", cudaSurfaceType2DLayered, 10, 8, 7, 8, 6, 5, cudaArraySurfaceLoadStore | cudaArrayLayered,
     10, 8, 7, 8, 6, 5, 3, 3, 2, 2, 1, 1, 4, 3, 3},
    {"Cubemap", cudaSurfaceTypeCubemap, 8, 8, 6, 6, 6, 6, cudaArraySurfaceLoadStore | cudaArrayCubemap,
     8, 8, 6, 6, 6, 6, 3, 4, 1, 1, 2, 2, 3, 2, 3},
    {"CubemapLayered", cudaSurfaceTypeCubemapLayered, 7, 7, 18, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     7, 7, 18, 5, 5, 12, 2, 3, 7, 1, 1, 4, 3, 2, 5},
};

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

static unsigned char dst_bg_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(1 + ((x * 29 + y * 53 + z * 89 + b * 17 + 7) % 125));
}

static unsigned char src_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(129 + ((x * 41 + y * 67 + z * 97 + b * 23 + 11) % 125));
}

// Stage opaque cudaArray_t via public D2H cudaMemcpy3D and read every cell through BOTH
// surf*read forms (pointer-out and return-value) via tests/surface/access.cu.
template <class T>
static std::vector<unsigned char> read_array_via_surface_both(int kind, cudaArray_t arr,
                                                              size_t w, size_t h, size_t d,
                                                              size_t& read_checks) {
  constexpr size_t elem = sizeof(T);
  const size_t total = w * h * d;
  std::vector<unsigned char> staged(total * elem, 0);

  cudaMemcpy3DParms d2h{};
  d2h.srcArray = arr;
  d2h.dstPtr = make_cudaPitchedPtr(staged.data(), w * elem, w, h);
  d2h.extent = make_cudaExtent(w, h, d);
  d2h.kind = cudaMemcpyDeviceToHost;
  must_ok(cudaMemcpy3D(&d2h), "public D2H staging");

  emu::Surface surface(kind, staged.data(), staged.size(), int(elem), int(w), int(h), int(d));
  const cudaSurfaceObject_t obj = surface.object();
  std::vector<T> vals(total);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    size_t idx = 0;
    for (size_t z = 0; z < d; ++z) {
      for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
          T pair[2]{};
          Point p{int(x * elem), int(y), int(z)};
          load<T, cudaBoundaryModeTrap>(kind, obj, p, pair);
          if (std::memcmp(&pair[0], &pair[1], elem) != 0) std::exit(14);
          vals[idx++] = pair[1];
          read_checks += 2;
        }
      }
    }
  });
  std::vector<unsigned char> out(total * elem);
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

struct Stats {
  size_t copied_cells = 0;
  size_t untouched_dst_cells = 0;
  size_t untouched_src_cells = 0;
  size_t read_checks = 0;
};

template <class T>
static void run_case(const D2DCase& c, FILE* status_f, FILE* bytes_f, Stats& st) {
  constexpr size_t elem = sizeof(T);
  cudaChannelFormatDesc desc = channel_for_bytes(int(elem));
  cudaArray_t src_arr = nullptr, dst_arr = nullptr;
  must_ok(cudaMalloc3DArray(&src_arr, &desc, make_cudaExtent(c.s_ext_w, c.s_ext_h, c.s_ext_d), c.flags), "malloc src");
  must_ok(cudaMalloc3DArray(&dst_arr, &desc, make_cudaExtent(c.d_ext_w, c.d_ext_h, c.d_ext_d), c.flags), "malloc dst");

  std::vector<unsigned char> src_init(c.sw * c.sh * c.sd * elem);
  for (size_t z = 0; z < c.sd; ++z)
    for (size_t y = 0; y < c.sh; ++y)
      for (size_t x = 0; x < c.sw; ++x)
        for (size_t b = 0; b < elem; ++b)
          src_init[((z * c.sh + y) * c.sw + x) * elem + b] = src_byte(x, y, z, b);

  std::vector<unsigned char> dst_init(c.dw * c.dh * c.dd * elem);
  for (size_t z = 0; z < c.dd; ++z)
    for (size_t y = 0; y < c.dh; ++y)
      for (size_t x = 0; x < c.dw; ++x)
        for (size_t b = 0; b < elem; ++b)
          dst_init[((z * c.dh + y) * c.dw + x) * elem + b] = dst_bg_byte(x, y, z, b);

  cudaMemcpy3DParms h2d{};
  h2d.srcPtr = make_cudaPitchedPtr(src_init.data(), c.sw * elem, c.sw, c.sh);
  h2d.dstArray = src_arr;
  h2d.extent = make_cudaExtent(c.sw, c.sh, c.sd);
  h2d.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&h2d), "H2D src init");

  h2d.srcPtr = make_cudaPitchedPtr(dst_init.data(), c.dw * elem, c.dw, c.dh);
  h2d.dstArray = dst_arr;
  h2d.extent = make_cudaExtent(c.dw, c.dh, c.dd);
  must_ok(cudaMemcpy3D(&h2d), "H2D dst init");

  // Public runtime D2D array-to-array subregion copy.
  cudaMemcpy3DParms d2d{};
  d2d.srcArray = src_arr;
#ifdef FAULT_OFFSET_SHIFT
  d2d.srcPos = make_cudaPos(c.sx + 1, c.sy, c.sz);
#else
  d2d.srcPos = make_cudaPos(c.sx, c.sy, c.sz);
#endif
  d2d.dstArray = dst_arr;
  d2d.dstPos = make_cudaPos(c.dx, c.dy, c.dz);
  d2d.extent = make_cudaExtent(c.cw, c.ch, c.cd);
  d2d.kind = cudaMemcpyDeviceToDevice;
  cudaError_t err = cudaMemcpy3D(&d2d);

  std::vector<unsigned char> dst_after = read_array_via_surface_both<T>(c.kind, dst_arr, c.dw, c.dh, c.dd, st.read_checks);
  std::vector<unsigned char> src_after = read_array_via_surface_both<T>(c.kind, src_arr, c.sw, c.sh, c.sd, st.read_checks);

  size_t src_changed = 0;
  for (size_t i = 0; i < src_init.size(); ++i) {
    if (src_after[i] != src_init[i]) src_changed++;
  }
  st.untouched_src_cells += c.sw * c.sh * c.sd;

#ifndef FAULT_OFFSET_SHIFT
  if (err != cudaSuccess || src_changed != 0) {
    std::fprintf(stderr, "%s/%zu: D2D failed (err=%d, src_changed=%zu)\n", c.name, elem, int(err), src_changed);
    std::exit(15);
  }
  for (size_t z = 0; z < c.dd; ++z) {
    for (size_t y = 0; y < c.dh; ++y) {
      for (size_t x = 0; x < c.dw; ++x) {
        const bool in_sub =
            (x >= c.dx && x < c.dx + c.cw) &&
            (y >= c.dy && y < c.dy + c.ch) &&
            (z >= c.dz && z < c.dz + c.cd);
        const size_t off = ((z * c.dh + y) * c.dw + x) * elem;
        for (size_t b = 0; b < elem; ++b) {
          const unsigned char want = in_sub
              ? src_byte(c.sx + (x - c.dx), c.sy + (y - c.dy), c.sz + (z - c.dz), b)
              : dst_bg_byte(x, y, z, b);
          if (dst_after[off + b] != want) {
            std::fprintf(stderr, "%s/%zu: dst cell mismatch at (%zu,%zu,%zu) byte %zu\n",
                         c.name, elem, x, y, z, b);
            std::exit(16);
          }
        }
        if (in_sub) st.copied_cells++;
        else st.untouched_dst_cells++;
      }
    }
  }
#endif

  std::fprintf(status_f, "%s %zu %d %zu %zu\n", c.name, elem, int(err), src_changed, dst_after.size());
  if (std::fwrite(dst_after.data(), 1, dst_after.size(), bytes_f) != dst_after.size()) std::exit(3);

  must_ok(cudaFreeArray(dst_arr), "free dst");
  must_ok(cudaFreeArray(src_arr), "free src");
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

  Stats total{};
  for (const auto& c : kCases) {
    Stats cs{};
    run_case<unsigned char>(c, sf, bf, cs);
    run_case<unsigned short>(c, sf, bf, cs);
    run_case<unsigned>(c, sf, bf, cs);
    run_case<uint2>(c, sf, bf, cs);
    run_case<uint4>(c, sf, bf, cs);
    std::printf("%-16s 5 widths: %4zu copied cells, %4zu untouched dst neighbors, %5zu untouched src cells\n",
                c.name, cs.copied_cells, cs.untouched_dst_cells, cs.untouched_src_cells);
    total.copied_cells += cs.copied_cells;
    total.untouched_dst_cells += cs.untouched_dst_cells;
    total.untouched_src_cells += cs.untouched_src_cells;
    total.read_checks += cs.read_checks;
  }
  std::fclose(sf);
  std::fclose(bf);
  std::printf("PUBLIC D2D PASS: %zu copied cells, %zu untouched dst neighbors, %zu untouched src cells, %zu surf*read checks\n",
              total.copied_cells, total.untouched_dst_cells, total.untouched_src_cells, total.read_checks);
  return 0;
}

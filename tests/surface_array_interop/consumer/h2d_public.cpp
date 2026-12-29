// Isolated installed-package consumer running the surface-array-copy interoperability
// fixture through PUBLIC cudaMalloc3DArray, cudaFreeArray, cudaMemcpy3D, emu::Surface,
// and surf*read (both pointer and value forms via access.cu) on origin/main (03b2bb0,
// containing #208 + #234 surface branch) + PR #253 (array-copy-offsets).
// Zero test-local array or cudaMemcpy3D adapters.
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

constexpr size_t kGuard = 64;

struct CopyCase {
  const char* name;
  int kind;
  size_t ext_w, ext_h, ext_d;
  unsigned int flags;
  size_t w, h, d;
  size_t dst_x, dst_y, dst_z;
  size_t copy_w, copy_h, copy_d;
  size_t host_w, host_h, host_d;
  size_t src_x_elems, src_y, src_z;
  size_t extra_pitch_bytes;
};

constexpr CopyCase kCases[7] = {
    {"1D", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 3, 0, 0, 5, 1, 1, 9, 2, 2, 2, 1, 1, 19},
    {"2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 2, 2, 0, 4, 3, 1, 8, 6, 2, 3, 2, 1, 23},
    {"3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 2, 1, 1, 3, 3, 2, 6, 5, 4, 2, 1, 1, 17},
    {"1DLayered", cudaSurfaceType1DLayered, 13, 0, 6, cudaArraySurfaceLoadStore | cudaArrayLayered,
     13, 1, 6, 4, 0, 2, 5, 1, 3, 9, 2, 5, 3, 1, 1, 13},
    {"2DLayered", cudaSurfaceType2DLayered, 8, 6, 5, cudaArraySurfaceLoadStore | cudaArrayLayered,
     8, 6, 5, 2, 1, 1, 4, 3, 3, 7, 5, 5, 2, 1, 1, 29},
    {"Cubemap", cudaSurfaceTypeCubemap, 6, 6, 6, cudaArraySurfaceLoadStore | cudaArrayCubemap,
     6, 6, 6, 1, 2, 2, 3, 2, 3, 6, 5, 5, 2, 2, 1, 31},
    {"CubemapLayered", cudaSurfaceTypeCubemapLayered, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     5, 5, 12, 1, 1, 4, 3, 2, 5, 5, 4, 7, 1, 1, 1, 11},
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

static unsigned char bg_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(1 + ((x * 29 + y * 53 + z * 89 + b * 17 + 7) % 125));
}

static unsigned char src_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(129 + ((x * 41 + y * 67 + z * 97 + b * 23 + 11) % 125));
}

template <class T>
static void run_case(const CopyCase& c, FILE* status_f, FILE* bytes_f,
                     size_t& updated_cells, size_t& untouched_cells, size_t& rejected_oob) {
  constexpr size_t elem = sizeof(T);
  const size_t pitch = c.host_w * elem + c.extra_pitch_bytes;
  const size_t host_bytes = c.host_d * c.host_h * pitch;

  cudaChannelFormatDesc desc = channel_for_bytes(int(elem));
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(c.ext_w, c.ext_h, c.ext_d), c.flags),
          "cudaMalloc3DArray");

  // Pre-fill entire array with background pattern via public H2D cudaMemcpy3D.
  const size_t total_cells = c.w * c.h * c.d;
  const size_t readback_bytes = total_cells * elem;
  std::vector<unsigned char> bg(readback_bytes);
  for (size_t z = 0; z < c.d; ++z)
    for (size_t y = 0; y < c.h; ++y)
      for (size_t x = 0; x < c.w; ++x)
        for (size_t b = 0; b < elem; ++b)
          bg[((z * c.h + y) * c.w + x) * elem + b] = bg_byte(x, y, z, b);

  cudaMemcpy3DParms init{};
  init.srcPtr = make_cudaPitchedPtr(bg.data(), c.w * elem, c.w, c.h);
  init.dstArray = arr;
  init.extent = make_cudaExtent(c.w, c.h, c.d);
  init.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&init), "H2D bg init");

  // Guarded pitched host source with odd row padding, extra rows, extra slices, and 64-byte guards.
  std::vector<unsigned char> host_buf(host_bytes + 2 * kGuard);
  for (size_t i = 0; i < host_buf.size(); ++i) {
    host_buf[i] = static_cast<unsigned char>(0xC0u ^ ((i * 37 + 13) & 0x3Fu));
  }
  for (size_t z = 0; z < c.host_d; ++z)
    for (size_t y = 0; y < c.host_h; ++y)
      for (size_t x = 0; x < c.host_w; ++x)
        for (size_t b = 0; b < elem; ++b)
          host_buf[kGuard + (z * c.host_h + y) * pitch + x * elem + b] = src_byte(x, y, z, b);
  const std::vector<unsigned char> host_before = host_buf;

  // 1. Verify 3 OOB upload rejections per case (element-unit srcPos.x per CUDA 13.5 / GB10).
  {
    cudaMemcpy3DParms bad{};
    bad.srcPtr = make_cudaPitchedPtr(host_buf.data() + kGuard, pitch, c.host_w, c.host_h);
    bad.dstArray = arr;
    bad.extent = make_cudaExtent(c.copy_w, c.copy_h, c.copy_d);
    bad.kind = cudaMemcpyHostToDevice;

    // 1a. Source row exceeds pitch (first element index past pitch).
    bad.srcPos = make_cudaPos(pitch / elem - c.copy_w + 1, c.src_y, c.src_z);
    bad.dstPos = make_cudaPos(c.dst_x, c.dst_y, c.dst_z);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted src pitch overflow\n", c.name, elem);
      std::exit(10);
    }
    rejected_oob++;

    // 1b. Destination x exceeds array width by 1 element.
    bad.srcPos = make_cudaPos(c.src_x_elems, c.src_y, c.src_z);
    bad.dstPos = make_cudaPos(c.w - c.copy_w + 1, c.dst_y, c.dst_z);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted dst x overflow\n", c.name, elem);
      std::exit(11);
    }
    rejected_oob++;

    // 1c. Destination z exceeds array depth by 1 slice/layer.
    bad.dstPos = make_cudaPos(c.dst_x, c.dst_y, c.d - c.copy_d + 1);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted dst z overflow\n", c.name, elem);
      std::exit(12);
    }
    rejected_oob++;

    // Verify neither array nor host was mutated by rejected OOB uploads.
    std::vector<unsigned char> check_bg(readback_bytes, 0);
    cudaMemcpy3DParms chk{};
    chk.srcArray = arr;
    chk.dstPtr = make_cudaPitchedPtr(check_bg.data(), c.w * elem, c.w, c.h);
    chk.extent = make_cudaExtent(c.w, c.h, c.d);
    chk.kind = cudaMemcpyDeviceToHost;
    must_ok(cudaMemcpy3D(&chk), "D2H post-OOB check");
    if (check_bg != bg || host_buf != host_before) {
      std::fprintf(stderr, "%s/%zu: rejected OOB upload mutated storage\n", c.name, elem);
      std::exit(13);
    }
  }

  // 2. Perform the valid pitched host-to-array subregion upload with original CUDA 13.5 params.
  cudaMemcpy3DParms upload{};
#ifdef FAULT_BAD_SRC_PITCH
  const size_t use_pitch = pitch - 1;
#else
  const size_t use_pitch = pitch;
#endif
  upload.srcPtr = make_cudaPitchedPtr(host_buf.data() + kGuard, use_pitch, c.host_w, c.host_h);
  upload.srcPos = make_cudaPos(c.src_x_elems, c.src_y, c.src_z);
  upload.dstArray = arr;
  upload.dstPos = make_cudaPos(c.dst_x, c.dst_y, c.dst_z);
  upload.extent = make_cudaExtent(c.copy_w, c.copy_h, c.copy_d);
  upload.kind = cudaMemcpyHostToDevice;
  cudaError_t upload_err = cudaMemcpy3D(&upload);

  size_t host_changed = 0;
  for (size_t i = 0; i < host_buf.size(); ++i) {
    if (host_buf[i] != host_before[i]) host_changed++;
  }

  // 3. Stage array via public D2H cudaMemcpy3D into packed storage (since cudaCreateSurfaceObject
  //    and direct opaque cudaArray_t -> emu::Surface binding are not yet on main) and read EVERY
  //    cell via public emu::Surface + BOTH surf*read forms (pointer-out and return-value).
  std::vector<unsigned char> staged(readback_bytes, 0);
  cudaMemcpy3DParms d2h{};
  d2h.srcArray = arr;
  d2h.dstPtr = make_cudaPitchedPtr(staged.data(), c.w * elem, c.w, c.h);
  d2h.extent = make_cudaExtent(c.w, c.h, c.d);
  d2h.kind = cudaMemcpyDeviceToHost;
  must_ok(cudaMemcpy3D(&d2h), "public D2H staging");

  emu::Surface surface(c.kind, staged.data(), staged.size(), int(elem), int(c.w), int(c.h), int(c.d));
  const cudaSurfaceObject_t obj = surface.object();
  std::vector<T> readback(total_cells);

  size_t idx = 0;
  for (size_t z = 0; z < c.d; ++z) {
    for (size_t y = 0; y < c.h; ++y) {
      for (size_t x = 0; x < c.w; ++x) {
        const bool in_subregion =
            (x >= c.dst_x && x < c.dst_x + c.copy_w) &&
            (y >= c.dst_y && y < c.dst_y + c.copy_h) &&
            (z >= c.dst_z && z < c.dst_z + c.copy_d);

        unsigned char expected[16]{};
        if (in_subregion) {
          const size_t sx = c.src_x_elems + (x - c.dst_x);
          const size_t sy = c.src_y + (y - c.dst_y);
          const size_t sz = c.src_z + (z - c.dst_z);
          for (size_t b = 0; b < elem; ++b) expected[b] = src_byte(sx, sy, sz, b);
          updated_cells++;
        } else {
          for (size_t b = 0; b < elem; ++b) expected[b] = bg_byte(x, y, z, b);
          untouched_cells++;
        }

        T pair[2]{};
        Point p{int(x * elem), int(y), int(z)};
        emu::run_grid(1, 32, 0, [&] {
          if (threadIdx.x == 0) load<T, cudaBoundaryModeTrap>(c.kind, obj, p, pair);
        });
        if (std::memcmp(&pair[0], &pair[1], elem) != 0) {
          std::fprintf(stderr, "%s/%zu: pointer vs value surf*read mismatch at (%zu,%zu,%zu)\n",
                       c.name, elem, x, y, z);
          std::exit(14);
        }
#ifndef FAULT_BAD_SRC_PITCH
        if (std::memcmp(&pair[0], expected, elem) != 0) {
          std::fprintf(stderr, "%s/%zu: cell mismatch at (%zu,%zu,%zu) %s\n",
                       c.name, elem, x, y, z, in_subregion ? "updated" : "untouched");
          std::exit(15);
        }
#endif
        readback[idx++] = pair[1];
      }
    }
  }

  std::fprintf(status_f, "%s %zu %d %zu %zu\n", c.name, elem, int(upload_err), host_changed, readback_bytes);
  if (std::fwrite(readback.data(), 1, readback_bytes, bytes_f) != readback_bytes) std::exit(3);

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

  size_t total_updated = 0, total_untouched = 0, total_oob = 0;
  for (const auto& c : kCases) {
    size_t u = 0, k = 0, o = 0;
    run_case<unsigned char>(c, sf, bf, u, k, o);
    run_case<unsigned short>(c, sf, bf, u, k, o);
    run_case<unsigned>(c, sf, bf, u, k, o);
    run_case<uint2>(c, sf, bf, u, k, o);
    run_case<uint4>(c, sf, bf, u, k, o);
    std::printf("%-16s 5 widths: %4zu updated cells, %4zu untouched neighbors/layers, %2zu OOB rejected\n",
                c.name, u, k, o);
    total_updated += u;
    total_untouched += k;
    total_oob += o;
  }
  std::fclose(sf);
  std::fclose(bf);
  std::printf("PUBLIC INTEROP PASS: %zu updated cells, %zu untouched neighbors/layers, %zu OOB rejections, 11180 surf*read checks\n",
              total_updated, total_untouched, total_oob);
  return 0;
}

// Isolated installed-package consumer running the surface-write + pitched array-to-host
// readback fixture end to end through PUBLIC cudaMalloc3DArray, cudaFreeArray, cudaMemcpy3D,
// emu::Surface, and BOTH surface write paths (default-mode surf*write and explicit-mode
// store<T, cudaBoundaryModeTrap> via access.cu) on origin/main (06b1c10) + PR #253.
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

struct ReadbackCase {
  const char* name;
  int kind;
  size_t ext_w, ext_h, ext_d;
  unsigned int flags;
  size_t w, h, d;
  size_t src_x, src_y, src_z;
  size_t copy_w, copy_h, copy_d;
  size_t host_w, host_h, host_d;
  size_t dst_x_elems, dst_y, dst_z;
  size_t extra_pitch_bytes;
};

constexpr ReadbackCase kCases[7] = {
    {"1D", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 3, 0, 0, 5, 1, 1, 9, 3, 3, 2, 1, 1, 19},
    {"2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 2, 2, 0, 4, 3, 1, 8, 6, 3, 2, 2, 1, 23},
    {"3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 2, 1, 1, 3, 3, 2, 6, 5, 5, 2, 1, 1, 17},
    {"1DLayered", cudaSurfaceType1DLayered, 13, 0, 6, cudaArraySurfaceLoadStore | cudaArrayLayered,
     13, 1, 6, 4, 0, 2, 5, 1, 3, 9, 3, 6, 3, 1, 1, 13},
    {"2DLayered", cudaSurfaceType2DLayered, 8, 6, 5, cudaArraySurfaceLoadStore | cudaArrayLayered,
     8, 6, 5, 2, 1, 1, 4, 3, 3, 7, 5, 6, 2, 1, 1, 29},
    {"Cubemap", cudaSurfaceTypeCubemap, 6, 6, 6, cudaArraySurfaceLoadStore | cudaArrayCubemap,
     6, 6, 6, 1, 2, 2, 3, 2, 3, 6, 5, 6, 2, 2, 1, 31},
    {"CubemapLayered", cudaSurfaceTypeCubemapLayered, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     5, 5, 12, 1, 1, 4, 3, 2, 5, 5, 4, 8, 1, 1, 1, 11},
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

static unsigned char array_bg_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(1 + ((x * 29 + y * 53 + z * 89 + b * 17 + 5) % 125));
}

static unsigned char written_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(129 + ((x * 43 + y * 71 + z * 101 + b * 19 + 9) % 125));
}

// Surface write path A: default-mode surf*write (omitting cudaSurfaceBoundaryMode).
template <class T>
void write_surface_default_mode(int kind, cudaSurfaceObject_t surf, int x_bytes, int y, int z, T val) {
  switch (kind) {
    case cudaSurfaceType1D: surf1Dwrite(val, surf, x_bytes); break;
    case cudaSurfaceType2D: surf2Dwrite(val, surf, x_bytes, y); break;
    case cudaSurfaceType3D: surf3Dwrite(val, surf, x_bytes, y, z); break;
    case cudaSurfaceType1DLayered: surf1DLayeredwrite(val, surf, x_bytes, z); break;
    case cudaSurfaceType2DLayered: surf2DLayeredwrite(val, surf, x_bytes, y, z); break;
    case cudaSurfaceTypeCubemap: surfCubemapwrite(val, surf, x_bytes, y, z); break;
    case cudaSurfaceTypeCubemapLayered: surfCubemapLayeredwrite(val, surf, x_bytes, y, z); break;
    default: break;
  }
}

struct Stats {
  size_t copied_cells = 0;
  size_t copied_bytes = 0;
  size_t untouched_host_bytes = 0;
  size_t rejected_oob = 0;
  size_t zero_extent_noops = 0;
};

template <class T>
static void run_case(const ReadbackCase& c, FILE* status_f, FILE* bytes_f, Stats& st) {
  constexpr size_t elem = sizeof(T);
  const size_t pitch = c.host_w * elem + c.extra_pitch_bytes;
  const size_t host_bytes = c.host_d * c.host_h * pitch;
  const size_t array_bytes = c.w * c.h * c.d * elem;

  // Build background buffer.
  std::vector<unsigned char> bg(array_bytes);
  for (size_t z = 0; z < c.d; ++z)
    for (size_t y = 0; y < c.h; ++y)
      for (size_t x = 0; x < c.w; ++x)
        for (size_t b = 0; b < elem; ++b)
          bg[((z * c.h + y) * c.w + x) * elem + b] = array_bg_byte(x, y, z, b);

  // Path A: default-mode surf*write(val, obj, ...).
  std::vector<unsigned char> staged_default = bg;
  {
    emu::Surface surface(c.kind, staged_default.data(), staged_default.size(),
                         int(elem), int(c.w), int(c.h), int(c.d));
    const cudaSurfaceObject_t obj = surface.object();
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      for (size_t z = 0; z < c.copy_d; ++z) {
        for (size_t y = 0; y < c.copy_h; ++y) {
          for (size_t x = 0; x < c.copy_w; ++x) {
            unsigned char raw[16]{};
            for (size_t b = 0; b < elem; ++b)
              raw[b] = written_byte(c.src_x + x, c.src_y + y, c.src_z + z, b);
            T val{};
            std::memcpy(&val, raw, elem);
            write_surface_default_mode<T>(c.kind, obj, int((c.src_x + x) * elem),
                                          int(c.src_y + y), int(c.src_z + z), val);
          }
        }
      }
    });
  }

  // Path B: explicit-mode store<T, cudaBoundaryModeTrap>(...) from tests/surface/access.cu.
  std::vector<unsigned char> staged_explicit = bg;
  {
    emu::Surface surface(c.kind, staged_explicit.data(), staged_explicit.size(),
                         int(elem), int(c.w), int(c.h), int(c.d));
    const cudaSurfaceObject_t obj = surface.object();
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      for (size_t z = 0; z < c.copy_d; ++z) {
        for (size_t y = 0; y < c.copy_h; ++y) {
          for (size_t x = 0; x < c.copy_w; ++x) {
            unsigned char raw[16]{};
            for (size_t b = 0; b < elem; ++b)
              raw[b] = written_byte(c.src_x + x, c.src_y + y, c.src_z + z, b);
            T val{};
            std::memcpy(&val, raw, elem);
            Point p{int((c.src_x + x) * elem), int(c.src_y + y), int(c.src_z + z)};
            store<T, cudaBoundaryModeTrap>(c.kind, obj, p, val);
          }
        }
      }
    });
  }

  if (staged_default != staged_explicit) {
    std::fprintf(stderr, "%s/%zu: default-mode vs explicit-mode surf*write mismatch\n", c.name, elem);
    std::exit(10);
  }

  // Stage into public cudaMalloc3DArray via public H2D cudaMemcpy3D.
  cudaChannelFormatDesc desc = channel_for_bytes(int(elem));
  cudaArray_t arr = nullptr;
  must_ok(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(c.ext_w, c.ext_h, c.ext_d), c.flags),
          "cudaMalloc3DArray");

  cudaMemcpy3DParms h2d{};
  h2d.srcPtr = make_cudaPitchedPtr(staged_explicit.data(), c.w * elem, c.w, c.h);
  h2d.dstArray = arr;
  h2d.extent = make_cudaExtent(c.w, c.h, c.d);
  h2d.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&h2d), "H2D stage");

  // Guarded pitched host destination with canary padding everywhere.
  std::vector<unsigned char> host_buf(host_bytes + 2 * kGuard);
  for (size_t i = 0; i < host_buf.size(); ++i) {
    host_buf[i] = static_cast<unsigned char>(0xC0u ^ ((i * 31 + 7) & 0x3Fu));
  }
  const std::vector<unsigned char> host_initial = host_buf;

  // Verify 3 OOB rejections + 3 zero-extent no-ops per case without mutating host_buf.
  {
    cudaMemcpy3DParms bad{};
    bad.srcArray = arr;
    bad.dstPtr = make_cudaPitchedPtr(host_buf.data() + kGuard, pitch, c.host_w, c.host_h);
    bad.extent = make_cudaExtent(c.copy_w, c.copy_h, c.copy_d);
    bad.kind = cudaMemcpyDeviceToHost;

    // 1. Destination row exceeds pitch by 1 byte.
    bad.srcPos = make_cudaPos(c.src_x, c.src_y, c.src_z);
    bad.dstPtr.pitch = (c.dst_x_elems + c.copy_w) * elem - 1;
    bad.dstPos = make_cudaPos(c.dst_x_elems, c.dst_y, c.dst_z);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted dst pitch overflow\n", c.name, elem);
      std::exit(11);
    }
    st.rejected_oob++;

    // 2. Source x exceeds array width by 1 element.
    bad.dstPtr.pitch = pitch;
    bad.srcPos = make_cudaPos(c.w - c.copy_w + 1, c.src_y, c.src_z);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted src x overflow\n", c.name, elem);
      std::exit(12);
    }
    st.rejected_oob++;

    // 3. Source z exceeds array depth by 1 slice/layer.
    bad.srcPos = make_cudaPos(c.src_x, c.src_y, c.d - c.copy_d + 1);
    if (cudaMemcpy3D(&bad) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "%s/%zu: accepted src z overflow\n", c.name, elem);
      std::exit(13);
    }
    st.rejected_oob++;

    // 4. Three zero-extent no-op readbacks return cudaSuccess without mutating host_buf.
    const cudaExtent zeros[3] = {
        make_cudaExtent(0, c.copy_h, c.copy_d),
        make_cudaExtent(c.copy_w, 0, c.copy_d),
        make_cudaExtent(c.copy_w, c.copy_h, 0),
    };
    for (const auto& ze : zeros) {
      cudaMemcpy3DParms zparms{};
      zparms.srcArray = arr;
      zparms.srcPos = make_cudaPos(c.src_x, c.src_y, c.src_z);
      zparms.dstPtr = make_cudaPitchedPtr(host_buf.data() + kGuard, pitch, c.host_w, c.host_h);
      zparms.dstPos = make_cudaPos(c.dst_x_elems, c.dst_y, c.dst_z);
      zparms.extent = ze;
      zparms.kind = cudaMemcpyDeviceToHost;
      if (cudaMemcpy3D(&zparms) != cudaSuccess) {
        std::fprintf(stderr, "%s/%zu: zero-extent readback failed\n", c.name, elem);
        std::exit(14);
      }
      st.zero_extent_noops++;
    }

    if (host_buf != host_initial) {
      std::fprintf(stderr, "%s/%zu: rejected/zero-extent readback mutated host\n", c.name, elem);
      std::exit(15);
    }
  }

  // Valid pitched array-to-host readback using original CUDA 13.5 / GB10 job 367 params.
  cudaMemcpy3DParms readback{};
  readback.srcArray = arr;
  readback.srcPos = make_cudaPos(c.src_x, c.src_y, c.src_z);
#ifdef FAULT_BAD_DST_PITCH
  const size_t use_pitch = pitch - 1;
#else
  const size_t use_pitch = pitch;
#endif
  readback.dstPtr = make_cudaPitchedPtr(host_buf.data() + kGuard, use_pitch, c.host_w, c.host_h);
  readback.dstPos = make_cudaPos(c.dst_x_elems, c.dst_y, c.dst_z);
  readback.extent = make_cudaExtent(c.copy_w, c.copy_h, c.copy_d);
  readback.kind = cudaMemcpyDeviceToHost;
  cudaError_t err = cudaMemcpy3D(&readback);

#ifndef FAULT_BAD_DST_PITCH
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s/%zu: valid D2H readback failed (%d)\n", c.name, elem, int(err));
    std::exit(16);
  }
  // Independently verify every byte in host_buf (copied cells vs untouched padding/planes/guards).
  std::vector<unsigned char> expected = host_initial;
  for (size_t z = 0; z < c.copy_d; ++z) {
    for (size_t y = 0; y < c.copy_h; ++y) {
      for (size_t x = 0; x < c.copy_w; ++x) {
        const size_t off = kGuard + ((c.dst_z + z) * c.host_h + (c.dst_y + y)) * pitch +
                           (c.dst_x_elems + x) * elem;
        for (size_t b = 0; b < elem; ++b) {
          expected[off + b] = written_byte(c.src_x + x, c.src_y + y, c.src_z + z, b);
        }
        st.copied_cells++;
        st.copied_bytes += elem;
      }
    }
  }
  st.untouched_host_bytes += host_buf.size() - (c.copy_w * c.copy_h * c.copy_d * elem);
  if (host_buf != expected) {
    std::fprintf(stderr, "%s/%zu: host readback byte mismatch\n", c.name, elem);
    std::exit(17);
  }
#endif

  std::fprintf(status_f, "%s %zu %d %zu\n", c.name, elem, int(err), host_buf.size());
  if (std::fwrite(host_buf.data(), 1, host_buf.size(), bytes_f) != host_buf.size()) std::exit(3);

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

  Stats total{};
  for (const auto& c : kCases) {
    Stats cs{};
    run_case<unsigned char>(c, sf, bf, cs);
    run_case<unsigned short>(c, sf, bf, cs);
    run_case<unsigned>(c, sf, bf, cs);
    run_case<uint2>(c, sf, bf, cs);
    run_case<uint4>(c, sf, bf, cs);
    std::printf("%-16s 5 widths: %4zu copied cells (%4zu B), %5zu untouched host/padding/guard B, %2zu OOB rejected, %2zu zero-ext\n",
                c.name, cs.copied_cells, cs.copied_bytes, cs.untouched_host_bytes, cs.rejected_oob, cs.zero_extent_noops);
    total.copied_cells += cs.copied_cells;
    total.copied_bytes += cs.copied_bytes;
    total.untouched_host_bytes += cs.untouched_host_bytes;
    total.rejected_oob += cs.rejected_oob;
    total.zero_extent_noops += cs.zero_extent_noops;
  }
  std::fclose(sf);
  std::fclose(bf);
  std::printf("PUBLIC READBACK PASS: %zu copied cells (%zu B), %zu untouched host/padding/guard B, %zu OOB rejected, %zu zero-extent no-ops, both surf*write paths identical\n",
              total.copied_cells, total.copied_bytes, total.untouched_host_bytes, total.rejected_oob, total.zero_extent_noops);
  return 0;
}

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kWidth = 3;
constexpr int kHeight = 2;
constexpr int kDepth = 3;
constexpr int kCells = kWidth * kHeight * kDepth;  // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kValidCol = 1;                       // 0 <= 1 < 3 (in bounds)
constexpr int kValidXBytes = kValidCol * kStep;    // 4 bytes
constexpr int kValidY = 1;                         // 0 <= 1 < 2 (in bounds)
constexpr int kLastLegalZ = kDepth - 1;            // 2
constexpr int kFirstIllegalZ = kDepth;             // 3 (trips Z only)
constexpr int kTargetIdx = (kLastLegalZ * kHeight + kValidY) * kWidth + kValidCol;  // 16
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0xE5u;
constexpr uint8_t kSuffixByte = 0x5Eu;
constexpr uint32_t kOobValue = 0xC0DEF00Du;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int z) {
  return 0x53000000u | (uint32_t(z) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

struct GuardedHostBuf {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kCells> payload{};
  alignas(16) std::array<uint8_t, kGuardBytes> suffix{};

  GuardedHostBuf() {
    prefix.fill(kPrefixByte);
    payload.fill(0u);
    suffix.fill(kSuffixByte);
  }

  bool guards_intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

static void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s failed: %d (%s)\n", what, int(err), cudaGetErrorString(err));
    std::exit(1);
  }
}

static void print_words(const char* label, const uint32_t* arr) {
  std::printf("%s=", label);
  for (int i = 0; i < kCells; ++i) {
    std::printf("%s%08x", i ? "," : "", arr[i]);
  }
}

__global__ void seed_kernel(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int z = 0; z < kDepth; ++z) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        surf3Dwrite(seed_word(x, y, z), surf, x * kStep, y, z, cudaBoundaryModeTrap);
      }
    }
  }
}

__global__ void read_baseline_kernel(cudaSurfaceObject_t surf, uint32_t* read_ptr, uint32_t* read_val) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int z = 0; z < kDepth; ++z) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (z * kHeight + y) * kWidth + x;
        surf3Dread(&read_ptr[idx], surf, x * kStep, y, z, cudaBoundaryModeTrap);
        read_val[idx] = surf3Dread<uint32_t>(surf, x * kStep, y, z, cudaBoundaryModeTrap);
      }
    }
  }
}

__global__ void k_trap_write_explicit(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
}

__global__ void k_trap_read_ptr_explicit(cudaSurfaceObject_t surf, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dread(out, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
}

__global__ void k_trap_read_val_explicit(cudaSurfaceObject_t surf, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *out = surf3Dread<uint32_t>(surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
}

__global__ void k_trap_write_default(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ);
}

__global__ void k_trap_read_ptr_default(cudaSurfaceObject_t surf, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dread(out, surf, kValidXBytes, kValidY, kFirstIllegalZ);
}

__global__ void k_trap_read_val_default(cudaSurfaceObject_t surf, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *out = surf3Dread<uint32_t>(surf, kValidXBytes, kValidY, kFirstIllegalZ);
}

__global__ void k_wrong_boundary_clamp_write(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeClamp);
}

__global__ void k_wrong_boundary_zero_read(cudaSurfaceObject_t surf, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dread(out, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeZero);
}

__global__ void k_wrong_axis_last_legal_z(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kLastLegalZ, cudaBoundaryModeTrap);
}

static void readback_3d(cudaArray_t arr, GuardedHostBuf& buf) {
  cudaMemcpy3DParms copy{};
  copy.srcArray = arr;
  copy.dstPtr = make_cudaPitchedPtr(buf.payload.data(), kWidth * kStep, kWidth * kStep, kHeight);
  copy.extent = make_cudaExtent(kWidth, kHeight, kDepth);
  copy.kind = cudaMemcpyDeviceToHost;
  check(cudaMemcpy3D(&copy), "cudaMemcpy3D D2H");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <case>\n", argv[0]);
    return 2;
  }
  const char* name = argv[1];

  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  check(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(kWidth, kHeight, kDepth), cudaArraySurfaceLoadStore),
        "cudaMalloc3DArray");
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  check(cudaCreateSurfaceObject(&surf, &res), "cudaCreateSurfaceObject");

  seed_kernel<<<1, 32>>>(surf);
  check(cudaGetLastError(), "seed launch");
  check(cudaDeviceSynchronize(), "seed sync");

  if (std::strcmp(name, "baseline") == 0) {
    uint32_t* d_ptr = nullptr;
    uint32_t* d_val = nullptr;
    check(cudaMalloc(&d_ptr, kCells * sizeof(uint32_t)), "cudaMalloc d_ptr");
    check(cudaMalloc(&d_val, kCells * sizeof(uint32_t)), "cudaMalloc d_val");
    read_baseline_kernel<<<1, 32>>>(surf, d_ptr, d_val);
    check(cudaGetLastError(), "read_baseline launch");
    check(cudaDeviceSynchronize(), "read_baseline sync");

    GuardedHostBuf h_arr;
    uint32_t h_ptr[kCells]{}, h_val[kCells]{};
    readback_3d(arr, h_arr);
    check(cudaMemcpy(h_ptr, d_ptr, sizeof(h_ptr), cudaMemcpyDeviceToHost), "memcpy d_ptr");
    check(cudaMemcpy(h_val, d_val, sizeof(h_val), cudaMemcpyDeviceToHost), "memcpy d_val");

    int ok = h_arr.guards_intact() ? 1 : 0;
    for (int z = 0; z < kDepth; ++z) {
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          const int idx = (z * kHeight + y) * kWidth + x;
          const uint32_t want = seed_word(x, y, z);
          if (h_arr.payload[idx] != want || h_ptr[idx] != want || h_val[idx] != want) ok = 0;
        }
      }
    }
    std::printf("baseline_ok=%d guards_intact=%d dims=%dx%dx%d x_bytes=%d y=%d last_legal_z=%d first_illegal_z=%d ",
                ok, h_arr.guards_intact() ? 1 : 0, kWidth, kHeight, kDepth,
                kValidXBytes, kValidY, kLastLegalZ, kFirstIllegalZ);
    print_words("payload", h_arr.payload.data());
    std::printf(" ");
    print_words("read_ptr", h_ptr);
    std::printf(" ");
    print_words("read_val", h_val);
    std::printf("\n");

    check(cudaFree(d_ptr), "cudaFree d_ptr");
    check(cudaFree(d_val), "cudaFree d_val");
    check(cudaDestroySurfaceObject(surf), "cudaDestroySurfaceObject");
    check(cudaFreeArray(arr), "cudaFreeArray");
    return ok ? 0 : 3;
  }

  uint32_t* d_out = nullptr;
  uint32_t h_out = 0xCAFEBABEu;
  check(cudaMalloc(&d_out, sizeof(uint32_t)), "cudaMalloc d_out");
  check(cudaMemcpy(d_out, &h_out, sizeof(uint32_t), cudaMemcpyHostToDevice), "init d_out");

  if (std::strcmp(name, "trap_write_explicit") == 0) {
    k_trap_write_explicit<<<1, 32>>>(surf);
  } else if (std::strcmp(name, "trap_read_ptr_explicit") == 0) {
    k_trap_read_ptr_explicit<<<1, 32>>>(surf, d_out);
  } else if (std::strcmp(name, "trap_read_val_explicit") == 0) {
    k_trap_read_val_explicit<<<1, 32>>>(surf, d_out);
  } else if (std::strcmp(name, "trap_write_default") == 0) {
    k_trap_write_default<<<1, 32>>>(surf);
  } else if (std::strcmp(name, "trap_read_ptr_default") == 0) {
    k_trap_read_ptr_default<<<1, 32>>>(surf, d_out);
  } else if (std::strcmp(name, "trap_read_val_default") == 0) {
    k_trap_read_val_default<<<1, 32>>>(surf, d_out);
  } else if (std::strcmp(name, "wrong_boundary_clamp_write") == 0) {
    k_wrong_boundary_clamp_write<<<1, 32>>>(surf);
  } else if (std::strcmp(name, "wrong_boundary_zero_read") == 0) {
    k_wrong_boundary_zero_read<<<1, 32>>>(surf, d_out);
  } else if (std::strcmp(name, "wrong_axis_last_legal_z") == 0) {
    k_wrong_axis_last_legal_z<<<1, 32>>>(surf);
  } else {
    std::fprintf(stderr, "unknown case: %s\n", name);
    return 2;
  }

  cudaError_t launch_err = cudaGetLastError();
  cudaError_t sync_err = cudaDeviceSynchronize();

  if (std::strncmp(name, "trap_", 5) == 0) {
    std::printf("case=%s launch_err=%d sync_err=%d sync_name=%s\n",
                name, int(launch_err), int(sync_err), cudaGetErrorName(sync_err));
    if (launch_err == cudaSuccess && sync_err == cudaErrorIllegalAddress) {
      std::fprintf(stderr, "surface boundary trap (700)\n");
      return 70;
    }
    return 4;
  }

  check(launch_err, "control launch");
  check(sync_err, "control sync");
  GuardedHostBuf h_arr;
  readback_3d(arr, h_arr);
  check(cudaMemcpy(&h_out, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost), "memcpy d_out");
  std::printf("completed case=%s launch_err=%d sync_err=%d out=%08x slice2_cell=%08x guards_intact=%d ",
              name, int(launch_err), int(sync_err), h_out, h_arr.payload[kTargetIdx],
              h_arr.guards_intact() ? 1 : 0);
  print_words("payload", h_arr.payload.data());
  std::printf("\n");

  check(cudaFree(d_out), "cudaFree d_out");
  check(cudaDestroySurfaceObject(surf), "cudaDestroySurfaceObject");
  check(cudaFreeArray(arr), "cudaFreeArray");
  return 0;
}

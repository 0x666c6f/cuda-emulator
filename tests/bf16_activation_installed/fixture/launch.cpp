// SPDX-License-Identifier: Apache-2.0
// Post-identity BF16 clamped ReLU^2 activation and guarded epilogue stores on the standalone CPU emulator.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACTIVATION_EXTRACT
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <mutex>
#include <unordered_map>
#include <vector>

#include "api.h"
#include "approx_ftz.h"
#ifdef ACTIVATION_EXTRACT
#include "approx_capture.h"
#endif
#include "cuda_builtins.h"

namespace {

static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4 && sizeof(uint16_t) == 2, "IEEE-754 binary32 host");

constexpr uint32_t kWarps = 16;
constexpr uint32_t kThreads = kWarps * 32;
constexpr uint32_t kTileCols = 16;
constexpr uint32_t kBlockCols = kWarps * kTileCols;  // 256
constexpr uint32_t kMaxBatches = 8;                  // 64 rows / 8 rows per batch
constexpr uint32_t kRedRows = 72;                    // 64 live rows and 8 dead ones
constexpr size_t kDynamicSmem = size_t(kRedRows) * kBlockCols * sizeof(float);  // 73728 bytes
constexpr size_t kEmuSmemGuard = 4096;
constexpr size_t kOuterGuard = 128;
constexpr size_t kAfterGuard = 4;  // the bytes right behind the output
constexpr size_t kFullWords = 65536;
constexpr size_t kProbeWords = 16;

alignas(128) thread_local float shared_buf[kRedRows * kBlockCols + kEmuSmemGuard / sizeof(float)];

struct alignas(16) AlignedBlock {
  uint8_t bytes[16];
};

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "bf16_relu2: %s\n", what);
  fflush(stderr);
  _Exit(2);
}

void require(bool ok, const char* what) {
  if (!ok) fail(what);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((b >> 16) | 0x0040u);
  const uint32_t lsb = (b >> 16) & 1u;
  return uint16_t((b + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_finite_rne(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t lsb = (b >> 16) & 1u;
  return uint16_t((b + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rtz(float x) {
  const uint32_t b = __float_as_uint(x);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  return uint16_t(b >> 16);
}

__device__ __forceinline__ float round_bf16(float x) {
  return bf16_to_f32(f32_to_bf16_rne(x));
}

// Host/device polynomial and threshold setup.
struct ClampP {
  float ex, two, s, from, c0, c1, c2, c3;

  bool set(float scale) {
    bool power = false;
    for (float q = 0.5f; q <= 256.0f; q *= 2.0f) power = power || (q == scale);
    s = power ? scale : 0.0f;
    const float i = power ? (1.0f / scale) : 0.0f;
    const float i2 = i * i;
    ex = 0x1.715476p+1f * i;
    two = -2.0f * s;
    from = 0x1.333334p-1f * s;
    c0 = 0x1.01e104p-6f * i2 * i2 * i2 * i2;
    c1 = -0x1.ac795cp-5f * i2 * i2 * i2;
    c2 = 0x1.10b282p-3f * i2 * i2;
    c3 = -0x1.5553dap-2f * i2;
    return power;
  }
};

constexpr uint32_t kLookupsPerOperation = 193354;
std::mutex lookup_mutex;
uint64_t measured[2]{};

#ifdef ACTIVATION_EXTRACT
FILE* trace = nullptr;
emu::ApproxFtzCapture capture;
#else
struct Lookup {
  uint32_t result;
  uint32_t remaining;
};

std::unordered_map<uint32_t, Lookup> lookups[2];

void load_lookups(const char* path) {
  FILE* trace = fopen(path, "rb");
  require(trace != nullptr, "cannot open lookup trace");
  uint32_t loaded[2]{};
  uint32_t record[3];
  size_t bytes;
  while ((bytes = fread(record, 1, sizeof record, trace)) != 0) {
    require(bytes == sizeof record, "truncated lookup trace");
    const auto [op, input, result] = record;
    require(op < 2, "invalid GB10 lookup operation");
    require(++loaded[op] <= kLookupsPerOperation, "extra GB10 lookup records");
    auto& lookup = lookups[op].try_emplace(input, Lookup{result, 0}).first->second;
    require(lookup.result == result, "conflicting GB10 results for one input");
    ++lookup.remaining;
  }
  require(!ferror(trace), "cannot read lookup trace");
  require(fclose(trace) == 0, "cannot close lookup trace");
  require(loaded[0] == kLookupsPerOperation && loaded[1] == kLookupsPerOperation,
          "GB10 lookup record count changed");
}
#endif

float compare_instruction(unsigned op, float input, float result) {
  const uint32_t word = __float_as_uint(input);
  const uint32_t actual = __float_as_uint(result);
  const std::lock_guard<std::mutex> lock(lookup_mutex);
  uint32_t expected = 0;
#ifdef ACTIVATION_EXTRACT
  require(capture.lookup(word, op, expected), "GB10 capture lookup failed");
  const uint32_t record[] = {op, word, expected};
  require(fwrite(record, sizeof record, 1, trace) == 1, "cannot write lookup trace");
#else
  const auto found = lookups[op].find(word);
  if (found == lookups[op].end() || found->second.remaining == 0) {
    fprintf(stderr, "op=%u input=%08x\n", op, word);
    fail("unexpected GB10 lookup operation or input multiplicity");
  }
  expected = found->second.result;
  --found->second.remaining;
#endif
  if (actual != expected) {
    fprintf(stderr, "op=%u input=%08x installed=%08x GB10=%08x\n",
            op, word, actual, expected);
    fail("installed helper differs from GB10");
  }
  ++measured[op];
  return result;
}

// The fast path uses the GB10 integer .approx.ftz.f32 functions.
__device__ __forceinline__ float clamp_tanh_cpu(float x, const ClampP& c) {
  x = fmaxf(x, 0.0f);
  if (x >= c.from) {
    const float exponent = __fmul_rn(x, c.ex);
    const float e = compare_instruction(0, exponent, emu::ex2_approx_ftz(exponent));
    const float den = __fadd_rn(e, 1.0f);
    const float q = compare_instruction(1, den, emu::rcp_approx_ftz(den));
    return __fmaf_rn(q, c.two, c.s);
  }
  const float z = __fmul_rn(x, x);
  float t = __fmaf_rn(z, c.c0, c.c1);
  t = __fmaf_rn(t, z, c.c2);
  t = __fmaf_rn(t, z, c.c3);
  t = __fmul_rn(t, z);
  return __fmaf_rn(t, x, x);
}

__device__ __forceinline__ uint32_t pack_pair_finite(float lo, float hi, bool store_rtz) {
  const uint16_t a = store_rtz ? f32_to_bf16_rtz(lo) : f32_to_bf16_finite_rne(lo);
  const uint16_t b = store_rtz ? f32_to_bf16_rtz(hi) : f32_to_bf16_finite_rne(hi);
  return uint32_t(a) | (uint32_t(b) << 16);
}

__device__ __forceinline__ uint32_t clamped_relu2_pair_cpu(float lo, float hi, const ClampP& c, bool store_rtz) {
  const uint32_t x = pack_pair_finite(lo, hi, false);
  const uint32_t r = pack_pair_finite(
      clamp_tanh_cpu(__uint_as_float(x << 16), c),
      clamp_tanh_cpu(__uint_as_float(x & 0xFFFF0000u), c),
      false);
  const float a = __uint_as_float(r << 16);
  const float b = __uint_as_float(r & 0xFFFF0000u);
  return pack_pair_finite(__fmul_rn(a, a), __fmul_rn(b, b), store_rtz);
}

__device__ __forceinline__ uint16_t clamped_relu2_general_word(float v, float scale, bool store_rtz) {
  const float x = round_bf16(v);
  const float c = round_bf16(scale * tanhf(x / scale));
  const float r = fmaxf(c, 0.0f);
  const float sq = __fmul_rn(r, r);
  return store_rtz ? f32_to_bf16_rtz(sq) : f32_to_bf16_rne(round_bf16(sq));
}

// Direct register-to-global epilogue.
__device__ __forceinline__ void put_direct(
    uint16_t* y, uint32_t m, uint32_t n, const ClampP& clamp, bool store_rtz,
    const float t[4], uint32_t row_base, uint32_t col_base, uint32_t lane) {
  const uint32_t r_lo = lane >> 2;
  const bool odd = (r_lo & 1u) != 0u;
  const bool up = (r_lo & 2u) != 0u;
  const uint32_t row = row_base + 2u * (lane & 3u) + (odd ? 1u : 0u);
  const bool live = row < m;
  const uint64_t at = uint64_t(row) * n + col_base;
  const uint32_t w0 = clamped_relu2_pair_cpu(t[0], t[1], clamp, store_rtz);
  const uint32_t w1 = clamped_relu2_pair_cpu(t[2], t[3], clamp, store_rtz);
  const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 4);
  const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 4);
  const uint32_t lo = odd ? __byte_perm(w0, s0, 0x3276u) : __byte_perm(w0, s0, 0x5410u);
  const uint32_t hi = odd ? __byte_perm(w1, s1, 0x3276u) : __byte_perm(w1, s1, 0x5410u);
  const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, up ? lo : hi, 8);
  if (live) {
    uint16_t* dst = y + at + (r_lo & 4u) + (up ? 8u : 0u);
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) != 0u) emu::stop("direct epilogue store is not 8-byte aligned");
    const uint2 out = up ? make_uint2(got, hi) : make_uint2(lo, got);
    memcpy(dst, &out, sizeof out);
  }
}

// Staged shared-memory epilogue.
__device__ __forceinline__ void store_indirect(
    uint16_t* y, uint32_t m, uint32_t n, float scale, bool store_rtz,
    const float* v, uint32_t row, uint32_t col) {
  const float v0 = v[0];
  const float v1 = v[1];
  if (row >= m || col >= n) return;
  uint16_t* dst = y + uint64_t(row) * n + col;
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) != 0u) emu::stop("staged epilogue store is not 4-byte aligned");
  const uint32_t packed = uint32_t(clamped_relu2_general_word(v0, scale, store_rtz)) |
                          (uint32_t(clamped_relu2_general_word(v1, scale, store_rtz)) << 16);
  memcpy(dst, &packed, sizeof packed);
}

__device__ void epilogue_kernel(
    const uint16_t* x, uint16_t* y, uint32_t m, uint32_t n,
    float scale, const ClampP& clamp, bool direct, bool store_rtz) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t r_lo = lane >> 2;
  const uint32_t tq = lane & 3u;
  const uint32_t nb_live = (m + 7u) / 8u;
  if (nb_live > kMaxBatches) emu::stop("row count exceeds fixture batch bound");
  const uint32_t tile = blockIdx.y * kWarps + warp;
  const bool live = tile < (n / kTileCols);

  float tot[kMaxBatches][4];
  for (uint32_t b = 0; b < kMaxBatches; ++b) {
    tot[b][0] = tot[b][1] = tot[b][2] = tot[b][3] = 0.0f;
    if (live && b < nb_live) {
      const uint32_t r0 = b * 8u + 2u * tq;
      const uint32_t r1 = r0 + 1u;
      const uint32_t c0 = tile * kTileCols + r_lo;
      const uint32_t c1 = c0 + 8u;
      if (r0 < m) {
        tot[b][0] = bf16_to_f32(x[uint64_t(r0) * n + c0]);
        tot[b][2] = bf16_to_f32(x[uint64_t(r0) * n + c1]);
      }
      if (r1 < m) {
        tot[b][1] = bf16_to_f32(x[uint64_t(r1) * n + c0]);
        tot[b][3] = bf16_to_f32(x[uint64_t(r1) * n + c1]);
      }
    }
  }

  if (direct) {
    if (!live) return;
    for (uint32_t b = 0; b < nb_live; ++b) {
      put_direct(y, m, n, clamp, store_rtz, tot[b], b * 8u, tile * kTileCols, lane);
    }
    return;
  }

  float* red = shared_buf;
  for (uint32_t rd = 0; rd * kRedRows < nb_live * 8u; ++rd) {
    if (rd) __syncthreads();
    for (uint32_t b = 0; b < nb_live; ++b) {
      if (b * 8u >= rd * kRedRows && b * 8u < (rd + 1u) * kRedRows) {
        float* dst = red + (b * 8u - rd * kRedRows + 2u * tq) * kBlockCols + warp * kTileCols + r_lo;
        dst[0] = tot[b][0];
        dst[kBlockCols] = tot[b][1];
        dst[8] = tot[b][2];
        dst[kBlockCols + 8u] = tot[b][3];
      }
    }
    __syncthreads();
    const uint32_t ch = warp % (kWarps / 4u);
    for (uint32_t rr = warp / (kWarps / 4u); rr < kRedRows; rr += 4u) {
      store_indirect(
          y, m, n, scale, store_rtz,
          red + rr * kBlockCols + ch * 64u + 2u * lane,
          rd * kRedRows + rr,
          blockIdx.y * kBlockCols + ch * 64u + 2u * lane);
    }
  }
}

void read_exact(uint8_t* dst, size_t n) {
  require(fread(dst, 1, n, stdin) == n, "truncated stdin stream");
}

void write_exact(const uint8_t* src, size_t n) {
  require(fwrite(src, 1, n, stdout) == n, "stdout write error");
}

void run_case(
    const std::vector<uint8_t>& guarded_in, uint32_t m, uint32_t n,
    float scale, size_t before, uint8_t fill, bool store_rtz) {
  const size_t payload_bytes = size_t(m) * n * sizeof(uint16_t);
  require(guarded_in.size() == 2 * kOuterGuard + payload_bytes, "input guard size mismatch");
  require(before == 8 || before == 4, "unexpected before offset");

  const std::vector<uint8_t> snapshot = guarded_in;
  const size_t total_out = kOuterGuard + before + payload_bytes + kAfterGuard + kOuterGuard;
  std::vector<AlignedBlock> storage((total_out + sizeof(AlignedBlock) - 1) / sizeof(AlignedBlock));
  uint8_t* raw = storage[0].bytes;
  require((reinterpret_cast<uintptr_t>(raw) & 15u) == 0u, "allocation not 16-byte aligned");
  memset(raw, fill, total_out);

  const uint16_t* x = reinterpret_cast<const uint16_t*>(guarded_in.data() + kOuterGuard);
  uint16_t* y = reinterpret_cast<uint16_t*>(raw + kOuterGuard + before);
  require((reinterpret_cast<uintptr_t>(y) & 7u) == (before == 8 ? 0u : 4u), "unexpected output alignment");

  ClampP clamp;
  const bool power_clamp = clamp.set(scale);
  const bool direct = power_clamp && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u);
  const dim3 grid(1u, (n + kBlockCols - 1u) / kBlockCols, 1u);

  emu::run_grid(grid, dim3(kThreads, 1u, 1u), kDynamicSmem, [&] {
    epilogue_kernel(x, y, m, n, scale, clamp, direct, store_rtz);
  });

  require(guarded_in == snapshot, "input or input guard mutated");
  write_exact(raw, total_out);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef ACTIVATION_EXTRACT
  require(argc == 3, "pass the full GB10 capture and a new output trace");
  trace = fopen(argv[2], "wbx");
  require(trace != nullptr, "cannot open output trace");
  const int fd = open(argv[1], O_RDONLY);
  require(fd >= 0, "cannot open capture");
  struct stat info{};
  require(fstat(fd, &info) == 0 && info.st_size == 2315280384LL, "wrong capture size");
  const size_t size = info.st_size;
  const void* data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  require(data != MAP_FAILED, "cannot map capture");
  require(capture.load(static_cast<const unsigned char*>(data), size), "invalid capture");
#else
  require(argc == 2, "pass the retained GB10 lookup trace");
  load_lookups(argv[1]);
#endif

  emu::require_build();
  emu::shared_region(shared_buf, sizeof shared_buf);

  const size_t full_in_bytes = 2 * kOuterGuard + kFullWords * sizeof(uint16_t);
  const size_t probe_in_bytes = 2 * kOuterGuard + kProbeWords * sizeof(uint16_t);
  std::vector<uint8_t> full_in(full_in_bytes);
  std::vector<uint8_t> probe_in(probe_in_bytes);
  read_exact(full_in.data(), full_in.size());
  read_exact(probe_in.data(), probe_in.size());
  require(fgetc(stdin) == EOF && !ferror(stdin), "unexpected trailing stdin bytes");

  constexpr uint8_t kFills[] = {0xA5u, 0x5Au};
  constexpr size_t kOffsets[] = {8u, 4u};

  // 1. Start with clamp = 1.0 across both 8-byte and 4-byte offsets and both guard fills.
  for (uint8_t fill : kFills) {
    for (size_t before : kOffsets) {
      run_case(full_in, 64u, 1024u, 1.0f, before, fill, false);
    }
  }

  // 2. Remaining ten clamps across both 8-byte and 4-byte offsets (including non-power-of-two 10.0).
  constexpr float kRestClamps[] = {0.5f, 2.0f, 4.0f, 8.0f, 10.0f, 16.0f, 32.0f, 64.0f, 128.0f, 256.0f};
  for (float scale : kRestClamps) {
    for (size_t before : kOffsets) {
      run_case(full_in, 64u, 1024u, scale, before, 0xA5u, false);
    }
  }

  // 3. Frozen discriminating wrong-rounding control: BF16 store truncation (RTZ) at clamp = 1.0.
  for (size_t before : kOffsets) {
    run_case(full_in, 64u, 1024u, 1.0f, before, 0xA5u, true);
  }

  // 4. Direct 1x16 unmapped special-value probe (NaNs, +-Inf, +-0.0, subnormals) at clamp = 1.0.
  for (size_t before : kOffsets) {
    run_case(probe_in, 1u, 16u, 1.0f, before, 0xA5u, false);
  }

  require(measured[0] == kLookupsPerOperation && measured[1] == kLookupsPerOperation,
          "GB10 comparison count changed");
  fprintf(stderr, "Matched %llu EX2 and %llu RCP words against retained GB10 capture\n",
          static_cast<unsigned long long>(measured[0]), static_cast<unsigned long long>(measured[1]));
#ifdef ACTIVATION_EXTRACT
  require(munmap(const_cast<void*>(data), size) == 0, "cannot unmap capture");
  require(fclose(trace) == 0, "cannot close lookup trace");
#else
  for (const auto& operation : lookups) {
    for (const auto& entry : operation) {
      require(entry.second.remaining == 0, "unused GB10 lookup records");
    }
  }
#endif
  require(fflush(stdout) == 0, "stdout flush failed");
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Standalone CPU emulator fixture for K03 fixed_digits / digit_pair group staging.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "api.h"
#include "cuda_builtins.h"

namespace {

static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4 && sizeof(uint16_t) == 2, "IEEE-754 binary32 host");

constexpr uint32_t kU4Warps = 24;
constexpr uint32_t kThreads = kU4Warps * 32;  // 768 threads, matching k_linear_u4
constexpr uint32_t kWordsPerGroup = 70;       // bst[64] + sd[4] + fe[2]
constexpr uint32_t kMaxGroups = 128;          // up to K = 4096
constexpr size_t kEmuSmemGuard = 4096;
constexpr size_t kOuterGuard = 128;

alignas(128) thread_local uint32_t shared_words[kMaxGroups * kWordsPerGroup + kEmuSmemGuard / sizeof(uint32_t)];

struct alignas(16) AlignedBlock {
  uint8_t bytes[16];
};

enum class Mode : uint32_t {
  kClean = 0,
  kTruncShift = 1,
  kRneTie = 2,
  kShift30Zero = 3,
};

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "fixed_digits: %s\n", what);
  fflush(stderr);
  exit(2);
}

void require(bool ok, const char* what) {
  if (!ok) fail(what);
}

/* ---- BEGIN VERBATIM k03_linear.cuh (eff3b1e1 lines 188-201) ---- */
__device__ __forceinline__ uint32_t fixed_digits(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  v = sh >= 31u ? 0u : (sh ? ((v >> (sh - 1u)) + 1u) >> 1 : v);
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

/* digit 2t + 16 · digit 2t+1 of a value's digits. */
__device__ __forceinline__ int digit_pair(uint32_t u, uint32_t t) {
  return ((int)(u << (28u - 8u * t)) >> 28) + 16 * ((int)(u << (24u - 8u * t)) >> 28);
}
/* ---- END VERBATIM k03_linear.cuh ---- */

// Negative-control wrong-rounding mutants at k03_linear.cuh:193.
__device__ __forceinline__ uint32_t fixed_digits_trunc_shift(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  v = sh >= 31u ? 0u : (v >> sh);
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

__device__ __forceinline__ uint32_t fixed_digits_rne_tie(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  if (sh >= 31u) {
    v = 0u;
  } else if (sh) {
    const uint32_t q = v >> sh;
    const uint32_t half = 1u << (sh - 1u);
    const uint32_t rem = v & ((1u << sh) - 1u);
    v = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
  }
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

__device__ __forceinline__ uint32_t fixed_digits_shift30_zero(uint32_t bf16, uint32_t emax) {
  const uint32_t a = bf16 & 0x7FFFu, e = a >> 7;
  const uint32_t m = (a & 0x7Fu) | (e ? 0x80u : 0u);
  const uint32_t sh = emax - (e ? e : 1u);
  uint32_t v = m << 22;
  v = sh >= 30u ? 0u : (sh ? ((v >> (sh - 1u)) + 1u) >> 1 : v);
  const int xi = (bf16 & 0x8000u) ? -(int)v : (int)v;
  return ((uint32_t)xi + 0x88888888u) ^ 0x88888888u;
}

__device__ __forceinline__ uint32_t eval_fixed_digits(uint32_t bf16, uint32_t emax, Mode mode) {
  switch (mode) {
    case Mode::kClean:
      return fixed_digits(bf16, emax);
    case Mode::kTruncShift:
      return fixed_digits_trunc_shift(bf16, emax);
    case Mode::kRneTie:
      return fixed_digits_rne_tie(bf16, emax);
    case Mode::kShift30Zero:
      return fixed_digits_shift30_zero(bf16, emax);
  }
  emu::stop("unknown staging mode");
}

__device__ __forceinline__ void check_and_store_pairs(int16_t* dst, uint32_t u) {
  const uint32_t v = u ^ 0x08080808u;
  for (uint32_t q = 0; q < 4u; ++q) {
    const int p = digit_pair(u, q);
    const int8_t b = static_cast<int8_t>((v >> (8u * q)) & 0xFFu);
    if (int(b) != p + 8) emu::stop("window s8 byte view disagrees with digit_pair + 8");
    dst[q] = static_cast<int16_t>(p);
  }
}

// Group staging loop from k03_linear.cu::k_linear_u4 (lines 241-273).
__device__ void stage_row_kernel(
    const uint16_t* x, uint32_t G, uint32_t* out_smem, int16_t* out_pairs, Mode mode) {
  if (G == 0u || G > kMaxGroups) emu::stop("group count outside fixture bound");
  uint32_t* smem = shared_words;
  const uint32_t nthreads = blockDim.x;
  const uint32_t tid = threadIdx.x;
  uint32_t* bst = smem;
  int* sd = (int*)(bst + G * 64u);
  float* fe = (float*)(sd + G * 4u);

  for (uint32_t i = tid; i < 8u * G; i += nthreads) {
    const uint32_t S = i >> 2, tt = i & 3u, g = S >> 1;
    const uint32_t* xw = (const uint32_t*)(x + S * 16u) + tt;
    const uint32_t p0 = xw[0], p1 = xw[4];
    uint32_t mx = max(max(p0 & 0x7FFFu, (p0 >> 16) & 0x7FFFu), max(p1 & 0x7FFFu, (p1 >> 16) & 0x7FFFu));
    for (int o = 1; o < 8; o <<= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const uint32_t emax = max(mx >> 7, 1u);
    const uint32_t u0 = eval_fixed_digits(p0 & 0xFFFFu, emax, mode);
    const uint32_t u1 = eval_fixed_digits(p0 >> 16, emax, mode);
    const uint32_t u2 = eval_fixed_digits(p1 & 0xFFFFu, emax, mode);
    const uint32_t u3 = eval_fixed_digits(p1 >> 16, emax, mode);
    for (uint32_t d = 0; d < 8u; d++) {
      const uint32_t s = 4u * d;
      bst[S * 32u + 4u * d + tt] =
          ((u0 >> s) & 15u) | (((u1 >> s) & 15u) << 4) | (((u2 >> s) & 15u) << 16) | (((u3 >> s) & 15u) << 20);
    }
    uint32_t a01, a23;
    {
      const int s0 = digit_pair(u0, 0) + digit_pair(u1, 0) + digit_pair(u2, 0) + digit_pair(u3, 0);
      const int s1 = digit_pair(u0, 1) + digit_pair(u1, 1) + digit_pair(u2, 1) + digit_pair(u3, 1);
      const int s2 = digit_pair(u0, 2) + digit_pair(u1, 2) + digit_pair(u2, 2) + digit_pair(u3, 2);
      const int s3 = digit_pair(u0, 3) + digit_pair(u1, 3) + digit_pair(u2, 3) + digit_pair(u3, 3);
      a01 = (uint32_t)(s0 + 1024) | ((uint32_t)(s1 + 1024) << 16);
      a23 = (uint32_t)(s2 + 1024) | ((uint32_t)(s3 + 1024) << 16);
    }
    for (int o = 1; o < 8; o <<= 1) {
      a01 += __shfl_xor_sync(0xFFFFFFFFu, a01, o);
      a23 += __shfl_xor_sync(0xFFFFFFFFu, a23, o);
    }
    if ((i & 7u) == 0u) {
      sd[g * 4u] = (int)(a01 & 0xFFFFu) - 8192;
      sd[g * 4u + 1u] = (int)(a01 >> 16) - 8192;
      sd[g * 4u + 2u] = (int)(a23 & 0xFFFFu) - 8192;
      sd[g * 4u + 3u] = (int)(a23 >> 16) - 8192;
      /* x = xi · 2^(emax − 156), in two factors. */
      const int ea = ((int)emax - 156) / 2, eb = ((int)emax - 156) - ea;
      fe[g * 2u] = (mx >> 7) == 255u ? __uint_as_float(0x7FC00000u) : __uint_as_float((uint32_t)(127 + ea) << 23);
      fe[g * 2u + 1u] = __uint_as_float((uint32_t)(127 + eb) << 23);
    }

    const uint32_t base_col = S * 16u + 2u * tt;
    check_and_store_pairs(out_pairs + base_col * 4u, u0);
    check_and_store_pairs(out_pairs + (base_col + 1u) * 4u, u1);
    check_and_store_pairs(out_pairs + (base_col + 8u) * 4u, u2);
    check_and_store_pairs(out_pairs + (base_col + 9u) * 4u, u3);
  }
  __syncthreads();

  const uint32_t total_words = G * kWordsPerGroup;
  for (uint32_t w = tid; w < total_words; w += nthreads) {
    out_smem[w] = smem[w];
  }
}

struct GuardedInput {
  std::vector<AlignedBlock> storage;
  size_t total_bytes = 0;
  uint32_t groups = 0;

  const uint8_t* raw() const { return storage[0].bytes; }
  uint8_t* raw() { return storage[0].bytes; }
};

GuardedInput read_guarded_row(uint32_t groups) {
  GuardedInput in;
  in.groups = groups;
  const size_t x_bytes = size_t(groups) * 32u * sizeof(uint16_t);
  in.total_bytes = 2u * kOuterGuard + x_bytes;
  in.storage.resize((in.total_bytes + sizeof(AlignedBlock) - 1u) / sizeof(AlignedBlock));
  require(fread(in.raw(), 1, in.total_bytes, stdin) == in.total_bytes, "truncated stdin stream");
  for (size_t i = 0; i < kOuterGuard; ++i) {
    require(in.raw()[i] == 0xD3u, "corrupted leading input guard on stdin");
    require(in.raw()[kOuterGuard + x_bytes + i] == 0xC7u, "corrupted trailing input guard on stdin");
  }
  return in;
}

void write_exact(const uint8_t* src, size_t n) {
  require(fwrite(src, 1, n, stdout) == n, "stdout write error");
}

void run_case(const GuardedInput& in, uint8_t fill, Mode mode) {
  const uint32_t G = in.groups;
  const size_t smem_bytes = size_t(G) * kWordsPerGroup * sizeof(uint32_t);
  const size_t pairs_bytes = size_t(G) * 32u * 4u * sizeof(int16_t);
  const size_t payload_bytes = smem_bytes + pairs_bytes;
  const size_t total_out = 2u * kOuterGuard + payload_bytes;

  std::vector<uint8_t> snapshot(in.raw(), in.raw() + in.total_bytes);
  std::vector<AlignedBlock> out_storage((total_out + sizeof(AlignedBlock) - 1u) / sizeof(AlignedBlock));
  uint8_t* out_raw = out_storage[0].bytes;
  require((reinterpret_cast<uintptr_t>(in.raw()) & 15u) == 0u, "input buffer not 16-byte aligned");
  require((reinterpret_cast<uintptr_t>(out_raw) & 15u) == 0u, "output buffer not 16-byte aligned");
  memset(out_raw, fill, total_out);

  const uint16_t* x = reinterpret_cast<const uint16_t*>(in.raw() + kOuterGuard);
  uint32_t* out_smem = reinterpret_cast<uint32_t*>(out_raw + kOuterGuard);
  int16_t* out_pairs = reinterpret_cast<int16_t*>(out_raw + kOuterGuard + smem_bytes);

  emu::run_grid(dim3(1u, 1u, 1u), dim3(kThreads, 1u, 1u), smem_bytes, [&] {
    stage_row_kernel(x, G, out_smem, out_pairs, mode);
  });

  require(memcmp(in.raw(), snapshot.data(), in.total_bytes) == 0, "input or input guard mutated");
  write_exact(out_raw, total_out);
}

}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(shared_words, sizeof shared_words);

  std::vector<GuardedInput> linear_rows;
  linear_rows.reserve(8);
  for (uint32_t r = 0; r < 8u; ++r) {
    linear_rows.push_back(read_guarded_row(48u));
  }
  GuardedInput edge_row = read_guarded_row(16u);
  GuardedInput multi_row = read_guarded_row(128u);
  require(fgetc(stdin) == EOF && !ferror(stdin), "unexpected trailing stdin bytes");

  // 1. All 8 linear.rs rows (K = 1536, G = 48); dual guard fills on rows 0 and 3.
  run_case(linear_rows[0], 0xA5u, Mode::kClean);
  run_case(linear_rows[0], 0x5Au, Mode::kClean);
  run_case(linear_rows[1], 0xA5u, Mode::kClean);
  run_case(linear_rows[2], 0xA5u, Mode::kClean);
  run_case(linear_rows[3], 0xA5u, Mode::kClean);
  run_case(linear_rows[3], 0x5Au, Mode::kClean);
  for (uint32_t r = 4u; r < 8u; ++r) {
    run_case(linear_rows[r], 0xA5u, Mode::kClean);
  }

  // 2. Synthetic 16-group boundary row (dual guard fills) and 128-group multi-iteration row.
  run_case(edge_row, 0xA5u, Mode::kClean);
  run_case(edge_row, 0x5Au, Mode::kClean);
  run_case(multi_row, 0xA5u, Mode::kClean);

  // 3. Predeclared wrong-rounding negative controls at k03_linear.cuh:193.
  run_case(linear_rows[3], 0xA5u, Mode::kTruncShift);
  run_case(edge_row, 0xA5u, Mode::kTruncShift);
  run_case(edge_row, 0xA5u, Mode::kRneTie);
  run_case(edge_row, 0xA5u, Mode::kShift30Zero);

  require(fflush(stdout) == 0, "stdout flush failed");
  return 0;
}

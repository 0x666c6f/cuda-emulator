// SPDX-License-Identifier: Apache-2.0 AND MIT
// MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
// Sparse projection fixture. Only the pinned scale helpers come from the consumer.
#include <algorithm>
#include <array>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include <k08_s2.cuh>

namespace {
using namespace s2;
using Bytes = std::vector<uint8_t>;
constexpr unsigned experts = 12, slots = 10, stored = 3403776, guard = 128;
constexpr unsigned w2 = kCodes + kPlane, s1 = kCodes, s2off = kRecord - kPlane;
constexpr unsigned windows[] = {1, 2, 3, 4, 5, 8, 9, 16, 24, 120};
static_assert(kPlane == 98304 && kOver == 58112 && kRecord == 3342336);
static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4 && stored == kRecord + kOver + 3328);
alignas(128) thread_local float shared[kLat + 8 + 1024];

void require(bool ok) {
  if (!ok) emu::stop("packed expert fixture invariant or stream error");
}

template <class T>
void read_items(T* data, size_t count) {
  require(fread(data, sizeof(T), count, stdin) == count);
}

template <class T>
void send(const T& data) {
  require(fwrite(data.data(), sizeof(*data.data()), data.size(), stdout) == data.size());
}

// All-zero E2M1 except a single +1 per row. The launch reads the code nibble from the record.
unsigned column(unsigned e, unsigned row, unsigned width) { return (37 * row + 13 * e) % width; }

void codes(uint8_t* dst, unsigned e, unsigned rows, unsigned width) {
  for (unsigned r = 0; r < rows; ++r) {
    const unsigned i = r * width + column(e, r, width);
    dst[i / 2] = uint8_t(2u << (4 * (i % 2)));
  }
}

struct Counts {
  uint32_t first = 0, second = 0;
};

// One block per expert. Use a serial prefix over flags in place of device atomics.
__global__ void pack(const uint8_t* rec, uint8_t* table, Counts* n) {
  const unsigned t = threadIdx.x;
  for (unsigned r = t; r < kMid; r += blockDim.x) {
    uint32_t values[6];
    memcpy(values, rec + s1 + r * kG1, sizeof values);
    uint64_t word;
    if (!pack_w1(word, values)) word = uint64_t{1} << 56;
    memcpy(table + 8 * r, &word, 8);
  }
  for (unsigned r = t; r < kLat; r += blockDim.x) {
    uint32_t values[32], base, delta[8] = {};
    memcpy(values, rec + s2off + r * kG2, sizeof values);
    if (!pack_w2(base, delta, values)) base = 255;
    table[kBases + r] = uint8_t(base);
    memcpy(table + kDeltas + 32 * r, delta, 32);
  }
  __syncthreads();
  if (t != 0) return;
  for (unsigned r = 0; r < kMid; ++r) {
    if (!table[8 * r + 7]) continue;
    require(n->first < kOverRows);
    memcpy(table + 8 * r, &n->first, 4);
    memcpy(table + kOver + kG1 * n->first, rec + s1 + kG1 * r, kG1);
    ++n->first;
  }
  for (unsigned r = 0; r < kLat; ++r) n->second += table[kBases + r] == 255;
}

enum Layout { Plain, Beside, Installed, Stored, Stale };

void append_table(uint8_t* rec, const uint8_t* image) {
  uint8_t* table = rec + kRecord;
  memcpy(table, image, kOver);
  for (unsigned r = 0; r < kMid; ++r) {
    if (table[8 * r + 7]) {
      memset(table + 8 * r, 0, 4);  // Format 22 has no overflow rank.
    } else {
      memset(rec + s1 + r * kG1, 0x5a, kG1);
    }
  }
  for (unsigned r = 0; r < kLat; ++r)
    if (table[kBases + r] != 255) memset(rec + s2off + r * kG2, 0x5a, kG2);
}

// Cross-check the line and wide unpackers for every group. The driver also compares
// against the original exponents, so two decoders agreeing on a wrong byte cannot pass.
__global__ void decode(Layout layout, const uint8_t* rec, const uint8_t* table, uint8_t* dst) {
  for (unsigned r = threadIdx.x; r < kMid; r += blockDim.x) {
    uint32_t lo, hi;
    memcpy(&lo, table + 8 * r, 4);
    memcpy(&hi, table + 8 * r + 4, 4);
    uint8_t* row = dst + r * kG1;
    if (hi & kFar) {
      require(layout >= Stored || lo < kOverRows);
      const auto* src = layout >= Stored ? w1_far<true>(table, r, lo) : w1_far<false>(table, r, lo);
      memcpy(row, src, kG1);
    } else {
      const auto d = w1_deltas(lo, hi);
      for (unsigned g = 0; g < kG1; ++g) {
        row[g] = (lo & 255) + ((d >> (2 * g)) & 3);
        require(row[g] == ((w1_three(lo, hi, g % 8) >> (8 * (g / 8))) & 255));
      }
      if (layout == Stale && blockIdx.x == 0 && r == 0) row[0] = rec[s1];
    }
  }
  for (unsigned r = threadIdx.x; r < kLat; r += blockDim.x) {
    uint8_t* row = dst + kPlane + r * kG2;
    const unsigned base = table[kBases + r];
    if (base == kFarBase) {
      memcpy(row, rec + s2off + r * kG2, kG2);
      continue;
    }
    uint32_t d[8];
    memcpy(d, table + kDeltas + 32 * r, 32);
    for (unsigned part = 0; part < 4; ++part) {
      const auto packed = w2_deltas(d, part);
      for (unsigned j = 0; j < 32; ++j) row[32 * part + j] = base + ((packed >> (2 * j)) & 3);
    }
    for (unsigned q = 0; q < 8; ++q) {
      uint32_t own = 0;
      for (unsigned i = 0; i < 4; ++i) own = w2_own(own, d[2 * i + q / 4], q, i);
      for (unsigned l = 0; l < 16; ++l) require(row[8 * l + q] == base + w2_delta(own, l));
    }
  }
}

struct Window {
  unsigned rows;
  std::vector<uint8_t> expert;
  std::vector<float> weight;
};

float coefficient(const uint8_t* matrix, const uint8_t* exps, unsigned i) {
  const unsigned nibble = (__ldg(matrix + i / 2) >> (4 * (i & 1))) & 15;
  require(nibble == 2);
  return __uint_as_float(scale_bits(exps[i / 32]));
}

uint16_t bf16(float x) {
  const uint32_t bits = __float_as_uint(x);
  return uint16_t((bits + 32767 + ((bits >> 16) & 1)) >> 16);
}

// One block per token. Inactive slots retain zero. No dense MMA or queue emulation.
__global__ void project(const Window& win, const uint8_t* records, unsigned stride, const uint8_t* scales,
                        uint16_t* h, float* y, uint16_t* out) {
  const unsigned t = blockIdx.x, lane = threadIdx.x;
  for (unsigned slot = t * slots; slot < (t + 1) * slots; ++slot) {
    const unsigned e = win.expert[slot];
    if (e == 255) continue;
    require(e < experts);
    const auto* rec = records + e * stride;
    const auto* exp = scales + e * 2 * kPlane;
    for (unsigned r = lane; r < kMid; r += 256) {
      const unsigned col = column(e, r, kLat);
      const float x = float(32u << ((t + col) % 3));
      const float z = x * coefficient(rec, exp, r * kLat + col);
      const float c = 16.0f * tanhf(z / 16.0f);
      h[slot * kMid + r] = emu::half_rn(c * c * 0.25f);
    }
    __syncthreads();
    for (unsigned r = lane; r < kLat; r += 256) {
      const unsigned col = column(e, r, kMid);
      const float a = emu::float_of_half(h[slot * kMid + col]);
      const float w = coefficient(rec + w2, exp + kPlane, r * kMid + col);
      y[slot * kLat + r] = (a * w) * win.weight[slot] * 4.0f;
    }
  }
  __syncthreads();
  float sq = 0;
  for (unsigned j = lane; j < kLat; j += 256) {
    float sum = 0;
    for (unsigned s = 0; s < slots; ++s) sum += y[(t * slots + s) * kLat + j];
    shared[j] = sum;
    sq = __fmaf_rn(sum, sum, sq);
  }
  for (unsigned step = 16; step; step /= 2) sq += __shfl_xor_sync(0xffffffffu, sq, step);
  if (lane % 32 == 0) shared[kLat + lane / 32] = sq;
  __syncthreads();
  float total = 0;
  for (unsigned i = 0; i < 8; ++i) total += shared[kLat + i];
  const float scale = 1.0f / sqrtf(total / kLat + 1e-5f);
  for (unsigned j = lane; j < kLat; j += 256) {
    const uint16_t weight = bf16(0.8f + float(j % 7) * 0.05f);
    out[t * kLat + j] = bf16(shared[j] * scale * __uint_as_float(uint32_t(weight) << 16));
  }
}

template <class T>
std::vector<T> buffer(size_t n) {
  std::vector<T> v(n + 2 * guard / sizeof(T));
  memset(v.data(), 0xcd, guard);
  memset(v.data() + v.size() - guard / sizeof(T), 0xcd, guard);
  return v;
}

void exercise(Layout layout, const Bytes& data, const Bytes& image, const std::vector<Window>& cases) {
  const unsigned stride = layout >= Stored ? stored : kRecord;
  Bytes decoded(experts * 2 * kPlane, 0xcd);
  emu::weights(data.data(), data.size());
  emu::run_grid(experts, 256, 0, [&] {
    const unsigned e = blockIdx.x;
    const auto* rec = data.data() + e * stride;
    auto* out = decoded.data() + e * 2 * kPlane;
    if (layout == Plain) {
      for (unsigned i = threadIdx.x; i < kPlane; i += 256) {
        out[i] = rec[s1 + i];
        out[kPlane + i] = rec[s2off + i];
      }
    } else {
      const auto* table = layout == Beside ? image.data() + e * kPlane : rec + (layout == Installed ? s1 : kRecord);
      decode(layout, rec, table, out);
    }
  });
  send(decoded);
  for (const auto& win : cases) {
    if (layout == Stale && win.rows != 120) continue;
    auto h = buffer<uint16_t>(win.rows * slots * kMid);
    auto y = buffer<float>(win.rows * slots * kLat);
    auto out = buffer<uint16_t>(win.rows * kLat);
    emu::run_grid(win.rows, 256, 4 * (kLat + 8), [&] {
      project(win, data.data(), stride, decoded.data(), h.data() + guard / 2,
              y.data() + guard / 4, out.data() + guard / 2);
    });
    send(h);
    if (layout != Stale) {
      send(y);
      send(out);
    }
  }
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  Bytes plain(experts * kRecord);
  for (unsigned e = 0; e < experts; ++e) {
    auto* rec = plain.data() + e * kRecord;
    codes(rec, e, kMid, kLat);
    codes(rec + w2, e, kLat, kMid);
    read_items(rec + s1, kPlane);
    read_items(rec + s2off, kPlane);
  }
  std::vector<Window> cases;
  for (unsigned rows : windows) {
    cases.push_back({rows, Bytes(rows * slots), std::vector<float>(rows * slots)});
    auto& w = cases.back();
    read_items(w.expert.data(), w.expert.size());
    read_items(w.weight.data(), w.weight.size());
  }
  require(fgetc(stdin) == EOF && !ferror(stdin));

  Bytes own = plain, image(experts * kPlane, 0x5a);
  std::array<Counts, experts> n{};
  emu::run_grid(experts, 256, 0, [&] {
    const unsigned e = blockIdx.x;
    auto* table = image.data() + e * kPlane;
    for (unsigned j = threadIdx.x; j < kPlane; j += 256) table[j] = 0;
    __syncthreads();
    pack(plain.data() + e * kRecord, table, &n[e]);
  });
  std::array<unsigned, 3> stats{};
  for (auto v : n) {
    stats[0] += v.first;
    stats[1] += v.second;
    stats[2] = std::max(stats[2], v.first);
  }
  send(stats);
  send(image);
  exercise(Plain, plain, image, cases);
  exercise(Beside, plain, image, cases);
  require(plain == own);
  Bytes records(experts * stored);
  for (unsigned e = 0; e < experts; ++e) {
    const auto* packed = image.data() + e * kPlane;
    auto* dst = records.data() + e * stored;
    memcpy(dst, plain.data() + e * kRecord, kRecord);
    append_table(dst, packed);
    require(!memcmp(dst, plain.data() + e * kRecord, s1));
    require(!memcmp(dst + w2, plain.data() + e * kRecord + w2, kCodes));
    auto* rec = own.data() + e * kRecord;
    memcpy(rec + s1, packed, kPlane);
    require(!memcmp(rec, plain.data() + e * kRecord, s1));
    require(!memcmp(rec + w2, plain.data() + e * kRecord + w2, kRecord - w2));
    require(fwrite(rec + s1, 1, kPlane, stdout) == kPlane);
    require(fwrite(dst + s1, 1, kPlane, stdout) == kPlane);
    require(fwrite(dst + s2off, 1, stored - s2off, stdout) == stored - s2off);
  }
  std::fill(image.begin(), image.end(), 0xa5);
  exercise(Installed, own, image, cases);
  exercise(Stored, records, image, cases);
  exercise(Stale, records, image, cases);
  require(!fflush(stdout));
}

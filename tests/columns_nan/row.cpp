// Synthetic NaN isolation check. See README.md for the closed-form byte oracle.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned width = 768, hidden = 4096, slots = 10;
alignas(128) thread_local uint8_t guard[4096];

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "columns_nan: %s\n", message);
    std::exit(1);
  }
}

// SplitMix64 of the token, 6 to 10. Expert identity and route weights are not modeled.
unsigned route_count(uint64_t t) {
  uint64_t x = t + 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return 6 + (x ^ (x >> 31)) % 5;
}

struct Frame {
  std::vector<uint16_t> h;
  std::vector<uint32_t> y;
  std::vector<uint16_t> out;
  explicit Frame(unsigned rows) : h(rows * slots * hidden), y(rows * slots * width), out(rows * width) {}
};

bool same(const Frame& a, const Frame& b) {
  return a.h == b.h && a.y == b.y && a.out == b.out;
}

// Predict the three tensors without evaluating any floating-point expression,
// projecting from h, reducing y or taking a result from the other layout.
Frame expected(unsigned rows) {
  constexpr uint16_t sums[] = {0x43c0, 0x43e0, 0x4400, 0x4410, 0x4420};
  Frame f(rows);
  for (unsigned t = 0; t < rows; ++t) {
    if (t == 1) continue;
    const unsigned n = route_count(t);
    for (unsigned s = 0; s < slots; ++s) {
      // 7 is the inverse of 3 modulo 10.
      if ((7 * (s + slots - t % slots)) % slots >= n) continue;
      const unsigned route = t * slots + s;
      for (unsigned i = 0; i < hidden; i += 32) f.h[route * hidden + i] = 0x5400;
      for (unsigned j = 19; j < width; j += 32) f.y[route * width + j] = 0x42800000;
    }
    for (unsigned j = 19; j < width; j += 32) f.out[t * width + j] = sums[n - 6];
  }
  return f;
}

Frame project(const std::vector<uint16_t>& x, unsigned rows, bool columns, unsigned tap) {
  Frame f(rows);
  std::vector<unsigned> visits(rows);
  emu::run_grid(rows, 32, 0, [&] {
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const float a = emu::float_of_half(x[t * width + tap]);
    const unsigned n = route_count(t);
    for (unsigned r = 0; r < n; ++r) {
      const unsigned route = t * slots + (3 * r + t) % slots;
      uint16_t* h = f.h.data() + route * hidden;
      uint32_t* y = f.y.data() + route * width;
      // One synthetic weight per hidden unit. Retain the scalar clamped
      // ReLU squared and the factor of 1/4 from the W1 epilogue.
      const float dot = __fmul_rn(a, lane == 0 ? 1.0f : -1.0f);
      const float c = 16.0f * tanhf(dot / 16.0f);
      const unsigned invalid = __ballot_sync(0xffffffffu, c != c);
      require(invalid == (t == 1 && tap == 7 ? 0xffffffffu : 0u), "unexpected NaN mask before ReLU");
      const float positive = fmaxf(c, 0.0f);
      const uint16_t word = emu::half_rn(positive * positive * 0.25f);
      for (unsigned i = lane; i < hidden; i += 32) h[i] = word;
      __syncthreads();
      if (lane == 0) ++visits[t];
      if (!columns) {
        for (unsigned j = lane; j < width; j += 32)
          y[j] = __float_as_uint(emu::float_of_half(h[4095 - 5 * j]));
      } else {
        // Visit the transpose by hidden column, emitting only nonzero sources.
        const unsigned active = __ballot_sync(0xffffffffu, word != 0);
        require(active == (invalid ? 0u : 1u), "unexpected active columns after ReLU");
        if (active & (1u << lane)) {
          for (unsigned i = lane; i < hidden; i += 32) {
            const unsigned distance = hidden - 1 - i;
            if (distance % 5 == 0 && distance / 5 < width)
              y[distance / 5] = __float_as_uint(emu::float_of_half(h[i]));
          }
        }
      }
    }
    __syncthreads();
    for (unsigned j = lane; j < width; j += 32) {
      float sum = 0;
      for (unsigned s = 0; s < slots; ++s)
        sum = __fadd_rn(sum, __uint_as_float(f.y[(t * slots + s) * width + j]));
      // These small multiples of 64 are exactly representable in BF16.
      f.out[t * width + j] = __float_as_uint(sum) >> 16;
    }
  });
  for (unsigned t = 0; t < rows; ++t)
    require(visits[t] == route_count(t), "missing route, including a zero-only route");
  return f;
}

void check(unsigned rows) {
  std::vector<uint16_t> x(rows * width);
  for (unsigned t = 0; t < rows; ++t) {
    x[t * width] = 0x5080;  // 36
    x[t * width + 6] = x[t * width + 7] = 0x5c00;  // 256
  }
  x[width + 7] = 0x7e00;
  const Frame want = expected(rows);
  const Frame plain = project(x, rows, false, 7);
  Frame columns = project(x, rows, true, 7);
  require(same(plain, want), "row projection differs from oracle");
  require(same(columns, want), "column projection differs from oracle");

  // A bug common to both paths: bypass the NaN by reading its finite neighbor.
  if (rows == 3) {
    const Frame left = project(x, rows, false, 6);
    const Frame right = project(x, rows, true, 6);
    require(same(left, right) && !same(left, want), "wrong tap escaped or layouts disagree");
    const auto* got = reinterpret_cast<const unsigned char*>(left.h.data());
    const auto* ref = reinterpret_cast<const unsigned char*>(want.h.data());
    require(!memcmp(got, ref, 81921) && ref[81921] == 0 && got[81921] == 0x54,
            "wrong tap did not fail at the predicted byte");
    std::puts("rejected shared tap 6 at h[byte 81921]: 00 -> 54");
  }

  // Isolate each comparison, including the last byte of the largest pass.
  columns.h[slots * hidden] = 0x8000;
  require(!same(columns, want), "accepted negative zero in h");
  columns.h[slots * hidden] = 0;
  columns.y.back() ^= 0x01000000u;
  require(!same(columns, want), "missed final y byte");
  columns.y.back() ^= 0x01000000u;
  columns.out.back() ^= 0x0100;
  require(!same(columns, want), "missed final out byte");
  columns.out.back() ^= 0x0100;
  require(same(columns, want), "failed to restore controls");
  std::printf("rows=%u matched h/y/out, rejected signed zero and both tail changes\n", rows);
}
}  // namespace

int main() {
  const uint16_t one = 1;
  require(*reinterpret_cast<const unsigned char*>(&one) == 1, "requires little endian");
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  for (unsigned rows : {3u, 12u, 24u, 900u}) check(rows);
}

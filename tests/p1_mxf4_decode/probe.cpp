// SPDX-License-Identifier: Apache-2.0
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_emu.h" // adapters/sparkplug
#include "probe.cuh"

thread_local int p1::emu_rounding = 0;

namespace {
using p1::Digits;
#include "digits.inc"
#include "mix.inc"

template <class T>
struct Plane {
  static constexpr size_t pad = 128 / sizeof(T);
  std::vector<T> buf;
  explicit Plane(size_t n) : buf(n + 2 * pad) { memset(buf.data(), 0xad, buf.size() * sizeof(T)); }
  T* data() { return buf.data() + pad; }
  size_t size() const { return buf.size() - 2 * pad; }
  void emit() {
    if (fwrite(buf.data(), sizeof(T), buf.size(), stdout) != buf.size()) exit(3);
  }
};

void report(unsigned rows, unsigned k, unsigned digits) {
  fprintf(stderr, "%u %u %u %u %u\n", rows, k, digits, emu::B.grid.x, emu::B.dims.x);
}

void weights(unsigned rows, unsigned k) {
  const size_t n = rows * k;
  Plane<uint8_t> codes(n / 2), scales(n / 32);
  for (size_t i = 0; i < codes.size(); ++i) codes.data()[i] = uint8_t(mix(i));
  for (size_t i = 0; i < scales.size(); ++i) scales.data()[i] = uint8_t(64 + mix(i ^ 0x5ca1eULL) % 128);
  auto decode = [&] {
    Plane<float> out(n);
    emu::run_grid(rows / 16, 32, 0, [&] { p1::k_decode_a(codes.data(), scales.data(), rows, k, out.data()); });
    report(rows, k, 0);
    codes.emit();
    scales.emit();
    out.emit();
  };
  decode();
  // Exchange two complete scale words in the last row, including W1's short tile.
  auto tail = scales.data() + scales.size() - 8;
  for (unsigned j = 0; j < 4; ++j) std::swap(tail[j], tail[j + 4]);
  decode();
}

template <unsigned D>
void activations() {
  constexpr unsigned rows = 256, k = 768, n = rows * k;
  Plane<uint16_t> x(n);
  Plane<uint8_t> q(n / 2 * D), e(n / 32);
  for (size_t i = 0; i < n; ++i) x.data()[i] = uint16_t(mix(i) & ((mix(i / 32) & 3) ? 0xbfffu : 0x9fffu));
  const DigP p{x.data(), q.data(), e.data(), rows, k};
  emu::run_grid((n / 32 + 7) / 8, 256, 0, [&] { k_p1_digits<D>(p); });
  report(rows, k, D);
  auto decode = [&] {
    Plane<float> out(n);
    emu::run_grid(rows / 8, 32, 0, [&] { p1::k_decode_b<D>(q.data(), e.data(), rows, k, out.data()); });
    report(rows, k, D);
    x.emit();
    q.emit();
    e.emit();
    out.emit();
  };
  decode();
  // Replace the final column's least significant digit by +1 or +2.
  auto& v = q.data()[q.size() - 1];
  v = (v & 15u) | ((v >> 4) == 1 ? 0x20u : 0x10u);
  decode();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || std::fegetround() != FE_TONEAREST) return 2;
  alignas(128) static uint8_t region[4096];
  emu::shared_region(region, sizeof(region));
  if (!strcmp(argv[1], "W1")) weights(4096, 768);
  else if (!strcmp(argv[1], "W2")) weights(768, 4096);
  else if (!strcmp(argv[1], "D4")) activations<4>();
  else if (!strcmp(argv[1], "D3")) activations<3>();
  else return 2;
  return fflush(stdout) == 0 ? 0 : 3;
}

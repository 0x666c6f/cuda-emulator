// GEMM over five independently pitched submatrices. B is stored as K rows of N.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "api.h"
#include "mma_gb10.h"
#include "sqrt_bf16_rn.h"
#include "cuda_builtins.h"

namespace {
constexpr int M = 23, N = 19, K = 27, capacity = 2048;
struct View {
  int ld, first;
  int at(int r, int c) const { return first + r * ld + c; }
};
struct Layout { View a, b, c, fp, bf; };
constexpr Layout layouts[] = {
    {{33, 37}, {37, 79}, {29, 34}, {31, 69}, {36, 40}},
    {{43, 91}, {41, 47}, {39, 86}, {35, 38}, {42, 94}}};
struct Input {
  uint16_t a[capacity], b[capacity];
  float c[capacity];
};
struct Output {
  float fp[capacity];
  uint16_t bf[capacity];
};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(Input) == 16384 &&
              sizeof(Output) == 12288);
alignas(128) thread_local unsigned char guard[4096];
enum Fault { clean, tight_b, transpose_b, no_offset_b, tight_a, tight_c, tight_fp, tight_bf };

uint32_t pair(uint16_t lo, uint16_t hi) { return lo | (uint32_t(hi) << 16); }

void product(const Input& x, Output& y, Layout v, Fault f) {
  if (f == tight_b) v.b.ld = N;
  if (f == no_offset_b) v.b.first = 0;
  if (f == tight_a) v.a.ld = K;
  if (f == tight_c) v.c.ld = N;
  if (f == tight_fp) v.fp.ld = N;
  if (f == tight_bf) v.bf.ld = N + 1;  // next aligned pair
  const int lane = threadIdx.x % 32, g = lane / 4, u = 2 * (lane % 4);
  const int row = blockIdx.y * 16 + g;
  const int col = blockIdx.x * 16 + (threadIdx.x / 32) * 8;
  auto a = [&](int i, int k) -> uint16_t {
    return i < M && k < K ? x.a[v.a.at(i, k)] : 0;
  };
  auto b = [&](int k, int j) -> uint16_t {
    if (k >= K || j >= N) return 0;
    return x.b[f == transpose_b ? v.b.at(j, k) : v.b.at(k, j)];
  };
  float d[4];
  for (int r = 0; r < 4; ++r) {
    const int i = row + 8 * (r / 2), j = col + u + r % 2;
    d[r] = i < M && j < N ? x.c[v.c.at(i, j)] : 0;
  }
  for (int base = 0; base < K; base += 16) {
    uint32_t av[4], bv[2];
    for (int h = 0; h < 2; ++h) {
      const int k = base + u + 8 * h;
      av[2*h] = pair(a(row, k), a(row, k+1));
      av[2*h+1] = pair(a(row+8, k), a(row+8, k+1));
      // Neighbours in the B fragment are one physical row apart.
      bv[h] = pair(b(k, col+g), b(k+1, col+g));
    }
    emu::mma_gb10::bf16(d, av, bv);
  }
  for (int r = 0; r < 4; r += 2) {
    const int i = row + 4*r, j = col + u;
    if (i >= M || j >= N) continue;
    y.fp[v.fp.at(i, j)] = d[r];
    if (j+1 < N) y.fp[v.fp.at(i, j+1)] = d[r+1];
    const uint32_t p = emu::bf16x2_rn(d[r+1], d[r]);
    std::memcpy(&y.bf[v.bf.at(i, j)], &p, j+1 < N ? 4 : 2);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::strlen(argv[1]) != 1 || std::strlen(argv[2]) != 1 ||
      argv[1][0] < '0' || argv[1][0] > '1' || argv[2][0] < '0' || argv[2][0] > '7') return 2;
  const Layout v = layouts[argv[1][0] - '0'];
  const Fault f = Fault(argv[2][0] - '0');
  static Input x, saved;
  static Output y;
  if (std::fread(&x, 1, sizeof x, stdin) != sizeof x || std::fgetc(stdin) != EOF || std::ferror(stdin)) return 3;
  saved = x;
  std::memset(&y, 0xa5, sizeof y);
  emu::require_build();
  emu::B.rng = 2200;
  emu::shared_region(guard, sizeof guard);
  emu::run_grid(dim3((N+15)/16, (M+15)/16), 64, 0, [=] { product(x, y, v, f); });
  if (emu::launch_count() != 1 || std::memcmp(&x, &saved, sizeof x)) return 4;
  if (std::fwrite(&y, 1, sizeof y, stdout) != sizeof y || std::fflush(stdout)) return 5;
}

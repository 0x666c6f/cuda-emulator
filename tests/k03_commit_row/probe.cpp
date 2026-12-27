// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_emu.h>
#include "api.h"
#include "int_mma.h"

namespace {
constexpr unsigned N = 4096, K = 3072, G = K / 32, stride = G * 296, weights_size = N / 16 * stride;
constexpr unsigned input_size = weights_size + 3 * (K + N) * 2;
constexpr size_t dynamic_bytes = 34560;
alignas(128) thread_local uint32_t smem[(dynamic_bytes + 4096) / 4];  // run_grid guard
unsigned launches, lanes, blocks, first_block, last_block;
bool refuse;
// Only in a temporary negative-control copy of the source.
bool wrong_x, wrong_y;

template<class... Params, class... Args>
void run_one(const char* name, void (*kernel)(Params...), dim3 grid, dim3 block, size_t bytes, Args&&... args) {
  if (strcmp(name, "k_linear_u4") || launches++ || grid.x != 86 || grid.y != 1 || grid.z != 1 ||
      block.x != 768 || block.y != 1 || block.z != 1 || bytes != dynamic_bytes)
    emu::stop("unexpected commit dispatch");
  emu::shared_region(smem, sizeof(smem));
  emu::run_grid(grid, block, bytes, [&] {
    if (!threadIdx.x) {
      if (!blocks++) first_block = blockIdx.x;
      last_block = blockIdx.x;
    }
    kernel(args...);
  });
}

int issue(int* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1, int zero) {
  if (zero || refuse) emu::no_instruction();
  ++lanes;
  k03_int_mma::mma<4>(d, a0, a1, a2, a3, b0, b1);
  return 0;
}
}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) run_one(#kernel, kernel, __VA_ARGS__)
// The source hash pins the single admitted zero-C u4.s4 instruction at line 168.
#undef volatile
#define K03_AT_(n) K03_AT_##n
#define K03_AT(n) K03_AT_(n)
#define K03_AT_168 issue(d, a0, a1, a2, a3, b0, b1, zero)
#define K03_AT_355 (emu::no_instruction(), 0)
#define K03_AT_426 (emu::no_instruction(), 0)
#define K03_AT_613 (emu::no_instruction(), 0)
#define K03_AT_619 (emu::no_instruction(), 0)
#define volatile(...) ("" : : "r"(K03_AT(__LINE__)))
#include "k03_linear.cu"
#undef volatile

bool spk_linear_batch_takes(const SpkLinearArgs*) { emu::stop("batch selector"); }
SpkStatus spk_linear_batch(SpkRt*, const SpkLinearArgs*, bool) { emu::stop("batch"); }
bool spk_linear_fp8_takes(const SpkLinearArgs*) { emu::stop("FP8 selector"); }
SpkStatus spk_linear_fp8(SpkRt*, const SpkLinearArgs*) { emu::stop("FP8"); }

int main(int argc, char** argv) {
  if (argc != 4 || (strcmp(argv[1], "0") && strcmp(argv[1], "2"))) return 2;
  emu::require_build();
  emu::B.rng = strtoull(argv[2], nullptr, 10);
  const bool missing = !strcmp(argv[3], "missing");
  refuse = !strcmp(argv[3], "unmapped");
  wrong_x = !strcmp(argv[3], "x");
  wrong_y = !strcmp(argv[3], "y");
  if (!(missing || refuse || wrong_x || wrong_y || !strcmp(argv[3], "run"))) return 2;
  std::vector<uint4> storage(input_size / 16);
  auto* w = reinterpret_cast<unsigned char*>(storage.data());
  if (fread(w, 1, input_size, stdin) != input_size || getchar() != EOF) return 2;
  // Reuse of scratch lines must not change any shared scale or zero-point word.
  for (unsigned tile = 0; tile < N / 16; ++tile) {
    auto* scales = w + tile * stride + G * 256;
    auto* zeros = scales + G * 32;
    for (unsigned g = 1; g < G; ++g)
      if (memcmp(scales, scales + g * 32, 32) || memcmp(zeros, zeros + g * 8, 8)) return 3;
  }
  const auto before = storage;
  alignas(128) float y[3 * N + 64];
  memset(y, 0xA5, sizeof y);
  memset(y + 32, 0, 3 * N * 4);
  SpkStepCtl ctl{};
  ctl.commit_row = argv[1][0] - '0';
  const auto saved = ctl;
  SpkLinearArgs a{};
  a.ctl = missing ? nullptr : &ctl;
  a.w.dev = w;
  a.w.bytes = weights_size;
  a.w.stride_bytes = stride;
  a.w.format = SPK_FMT_INT4G32_T16;
  a.w.n = N;
  a.w.k = K;
  a.w.group = 32;
  a.w.tile_rows = 16;
  a.w.sub_offsets[1] = G * 256;
  a.w.sub_offsets[2] = G * 288;
  a.x = w + weights_size;
  a.add = w + weights_size + 6 * K;
  a.y = y + 32;
  a.rows = 3;
  a.row_sel = SPK_ROWS_COMMIT;
  a.epilogue = SPK_EPI_F32;
  emu::weights(w, weights_size);
  auto* rt = emu::runtime(1);
  const auto rc = spk_k_linear_decode(rt, &a);
  if (memcmp(&ctl, &saved, sizeof ctl) || memcmp(w, before.data(), input_size)) return 5;
  if (missing)
    return rc == SPK_E_INVALID && !launches && !lanes && strstr(rt->err, "ROWS_COMMIT needs") ? 0 : 6;
  if (rc != SPK_OK || launches != 1 || blocks != 86 || lanes != 786432) return 7;
  fprintf(stderr, "%u %u %u %u\n", first_block, last_block, blocks, lanes);
  return fwrite(y, sizeof y, 1, stdout) == 1 ? 0 : 8;
}

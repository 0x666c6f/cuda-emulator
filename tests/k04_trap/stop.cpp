// SPDX-License-Identifier: Apache-2.0
// Calls Sparkplug's unchanged prefill launcher once with SPK_LINEAR_FP8 and, if the process aborts, says where and what had
// been written.
#include "cuda_emu.h" // adapters/sparkplug

#include <execinfo.h>
#include <signal.h>

#include <vector>

void fp8_region();
bool spk_linear_fp8_takes(const SpkLinearArgs*);

namespace {
constexpr uint8_t kFill = 0xEE;
constexpr uint32_t kTail = SPK_FP8_ROW_TAIL / 4u; // words behind the codes of a row: its scale and three zeros
uint32_t rows, k;
std::vector<uint64_t> weight, x, y, q;

size_t changed(const std::vector<uint64_t>& v, uint8_t was) {
  size_t n = 0;
  for (size_t i = 0; i < v.size() * 8u; i++) n += ((const uint8_t*)v.data())[i] != was;
  return n;
}

void report(const char* end) {
  size_t codes = 0;
  std::vector<uint32_t> tails;
  const uint32_t* w = (const uint32_t*)q.data();
  for (uint32_t r = 0; r < rows; r++, w += k / 4u + kTail) {
    for (uint32_t i = 0; i < k; i++) codes += ((const uint8_t*)w)[i] != kFill;
    for (uint32_t i = 0; i < kTail; i++)
      if (w[k / 4u + i] != 0xEEEEEEEEu) tails.insert(tails.end(), {r, i, w[k / 4u + i]});
  }
  printf("%s inputs %zu codes %zu y %zu tails", end, changed(weight, 0x3C) + changed(x, 0x3F), codes, changed(y, kFill));
  for (size_t i = 0; i < tails.size(); i += 3u) printf(" %u:%u:%u", tails[i], tails[i + 1u], tails[i + 2u]);
  printf("\n");
}

// The emulator aborts from ordinary code, never inside the C library, so this is safe here. SIGABRT still ends the process.
void aborted(int) {
  void* at[64];
  const int n = backtrace(at, 64);
  report("aborted");
  for (int i = 0; i < n; i++) printf("%p\n", at[i]);
  fflush(stdout);
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const bool int4 = !strcmp(argv[1], "INT4");
  const uint32_t n = SPK_FP8_MIN_N;
  rows = atoi(argv[2]), k = atoi(argv[3]);
  const uint32_t stride = k / 32u * (int4 ? 296u : 528u);
  emu::B.rng = strtoull(argv[4], nullptr, 0); // the order of the lanes and warps
  weight.assign(n / 16u * (size_t)stride / 8u, 0x3C3C3C3C3C3C3C3Cull);
  x.assign((size_t)rows * k / 4u, 0x3F3F3F3F3F3F3F3Full);
  y.assign((size_t)rows * n / 4u, 0xEEEEEEEEEEEEEEEEull);
  q.assign(rows * (size_t)(k + SPK_FP8_ROW_TAIL) / 8u, 0xEEEEEEEEEEEEEEEEull);

  SpkLinearArgs a = {};
  a.w.dev = weight.data(), a.w.bytes = weight.size() * 8u, a.w.format = int4 ? SPK_FMT_INT4G32_T16 : SPK_FMT_MXFP8_T16;
  a.w.n = n, a.w.k = k, a.w.stride_bytes = stride;
  a.x = x.data(), a.y = y.data(), a.rows = rows, a.epilogue = SPK_EPI_NONE, a.row_sel = SPK_ROWS_ALL, a.reserved = SPK_LINEAR_FP8;
  SpkRt* rt = emu::runtime(48);
  rt->fp8_q = q.data(), rt->fp8_bytes = q.size() * 8u;
  if (!spk_linear_fp8_takes(&a)) return 3;
  emu::weights(a.w.dev, a.w.bytes);
  fp8_region();
  void* warm[1];
  backtrace(warm, 1); // loads the unwinder before the handler needs it
  signal(SIGABRT, aborted);
  if (spk_k_linear_prefill(rt, &a) != SPK_OK) return 4;
  report("returned");
}

// SPDX-License-Identifier: Apache-2.0
// Calls the unchanged K03 batch launcher once and, if the process aborts, says where and what had been written.
#include "cuda_emu.h" // adapters/sparkplug

#include <execinfo.h>
#include <signal.h>

#include <vector>

void batch_region();
bool spk_linear_batch_takes(const SpkLinearArgs*);

namespace {
constexpr uint8_t kFill = 0xEE, kShared = 0xCD; // ours, and what run_grid puts into a block's shared memory
std::vector<uint64_t> weight, x, y, parts;

size_t changed(const void* p, size_t bytes, uint8_t was) {
  size_t n = 0;
  for (size_t i = 0; i < bytes; i++) n += ((const uint8_t*)p)[i] != was;
  return n;
}

void report(const char* end) {
  printf("%s inputs %zu shared %zu parts %zu y %zu\n", end, changed(weight.data(), weight.size() * 8u, 0x3C) + changed(x.data(), x.size() * 8u, 0x3F),
         changed(emu::B.sm, emu::B.sm_size, kShared), changed(parts.data(), parts.size() * 8u, kFill), changed(y.data(), y.size() * 8u, kFill));
}

// The emulator aborts from ordinary code, never inside the C library, so printf is safe here. SIGABRT still ends the process.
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
  const uint32_t rows = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]), stride = k / 32u * 296u;
  emu::B.rng = strtoull(argv[4], nullptr, 0); // the order of the lanes and warps
  weight.assign(n / 16u * (size_t)stride / 8u, 0x3C3C3C3C3C3C3C3Cull);
  x.assign((size_t)rows * k / 4u, 0x3F3F3F3F3F3F3F3Full);
  y.assign((size_t)rows * n / 2u, 0xEEEEEEEEEEEEEEEEull);
  parts.assign(SPK_LINEAR_PARTS_BYTES / 8u, 0xEEEEEEEEEEEEEEEEull);

  SpkLinearArgs a = {};
  a.w.dev = weight.data(), a.w.bytes = weight.size() * 8u, a.w.format = SPK_FMT_INT4G32_T16, a.w.n = n, a.w.k = k, a.w.stride_bytes = stride;
  a.x = x.data(), a.y = y.data(), a.rows = rows, a.epilogue = SPK_EPI_F32, a.row_sel = SPK_ROWS_ALL;
  SpkRt* rt = emu::runtime(48);
  rt->linear_parts[0] = parts.data();
  if (!spk_linear_batch_takes(&a)) return 3;
  emu::weights(a.w.dev, a.w.bytes);
  batch_region();
  void* warm[1];
  backtrace(warm, 1); // loads the unwinder before the handler needs it
  signal(SIGABRT, aborted);
  if (spk_k_linear_decode(rt, &a) != SPK_OK) return 4;
  report("returned");
}

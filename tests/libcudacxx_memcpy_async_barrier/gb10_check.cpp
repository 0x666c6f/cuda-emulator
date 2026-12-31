// SPDX-License-Identifier: Apache-2.0
// Emulator runner for tests/libcudacxx_memcpy_async/gb10_cases.h.
// Emits the same binary stream format as device.cu for bit-exact GB10 digest comparison.
#include <cuda/barrier>
#include "cuda_builtins.h"
#include "cuda_emu.h"
#include "gb10_cases.h"
#include <stdio.h>
#include <stdlib.h>

static uint8_t* g_src_ptr = nullptr;
static memcpy_async_gb10::GuardedBuf* g_dst_ptr = nullptr;
static uint64_t* g_out_ptr = nullptr;

static void capture_emu_kernel() {
  if (blockIdx.x == 0) {
    memcpy_async_gb10::run_all_block32(g_src_ptr, g_dst_ptr, g_out_ptr);
  }
}

int main() {
  alignas(64) uint8_t src_buf[256] = {};
  alignas(64) memcpy_async_gb10::GuardedBuf dst_buf = {};
  uint64_t out_buf[memcpy_async_gb10::kTotalWords] = {};

  g_src_ptr = src_buf;
  g_dst_ptr = &dst_buf;
  g_out_ptr = out_buf;

  alignas(16) uint8_t smem[4096] = {};
  emu::shared_region(smem, sizeof(smem));
  emu::run_grid({1, 1, 1}, {32, 1, 1}, 0, capture_emu_kernel);

  uint32_t offset = 0;
  for (uint32_t c = 0; c < memcpy_async_gb10::kNumCases; ++c) {
    printf("%s %u\n", memcpy_async_gb10::kCases[c].name, memcpy_async_gb10::kCases[c].count);
    fwrite(out_buf + offset, sizeof(uint64_t), memcpy_async_gb10::kCases[c].count, stdout);
    offset += memcpy_async_gb10::kCases[c].count;
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Linux test only. Guard all pointer operands, including all 128 caller result words.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include "api.h"
#include "cuda_builtins.h"
#include "mxf4_emu.h"

namespace {
struct Bank {
  float c[32][4];
  uint32_t a[4], b[2];
};
static_assert(sizeof(Bank) == 536);
Bank original{};
Bank* bank;
emu::Lane* seen[32];
bool armed = false, grid_context = false;
constexpr uint32_t sentinel = 0x76540000;
enum Site { running, before, after, callback };
Site site = running;

void prepare(bool unreadable = false) {
  void* region = mmap(nullptr, sizeof(Bank), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (region == MAP_FAILED) std::exit(8);
  for (auto& row : original.c)
    for (float& x : row) x = 1.0f;
  bank = new (region) Bank(original);
  if (mprotect(bank, sizeof(Bank), unreadable ? PROT_NONE : PROT_READ)) std::exit(9);
  armed = true;
}

void watch(unsigned l) {
  seen[l] = &emu::B.cur->lane;
  for (unsigned r = 0; r < 4; ++r) seen[l]->out[r] = sentinel + 4 * l + r;
}

void invoke(unsigned l, bool high, bool poison, bool grouped) {
  const uint32_t scale = poison ? 0xffffffffu : 0x7f7f7f7fu;
  if (grouped && high)
    emu::mma_mxf4_grouped<2, 1, 2, 3>(bank->c[l], bank->a, bank->b, scale, scale);
  else if (grouped)
    emu::mma_mxf4_grouped(bank->c[l], bank->a, bank->b, scale, scale);
  else if (high)
    p1::mma_mxf4_fragments<2, 1, 2, 3>(bank->c[l], bank->a, bank->b, scale, scale);
  else
    p1::mma_mxf4_fragments<0, 0, 0, 0>(bank->c[l], bank->a, bank->b, scale, scale);
}

void suspended(emu::Lane* const lanes[32]) {
  for (unsigned l = 0; l < 32; ++l)
    if (lanes[l] != seen[l]) std::_Exit(14);
  invoke(31, true, p1::emu_rounding != 0, grid_context);
}

void context(bool invalid, bool unreadable) {
  if (site == after) {
    // Complete a real warp instruction and check every word before the host misuse.
    float result[32][4]{};
    emu::run_grid(1, 32, 0, [&] {
      const unsigned l = threadIdx.x;
      const uint32_t v = l % 4 == 0 ? 2u : 0u;
      const uint32_t a[4] = {v, v}, b[2] = {v};
      p1::mma_mxf4_fragments<2, 1, 2, 3>(result[l], a, b, 0x7f7f7f7fu, 0x7f7f7f7fu);
    });
    for (auto& row : result)
      for (float v : row)
        if (emu::bits<uint32_t>(v) != 0x3f800000u) std::_Exit(15);
  }
  p1::emu_rounding = invalid ? 65536 : 0;
  prepare(unreadable);
  if (site == callback) {
    emu::run_grid(1, 32, 0, [] {
      const unsigned l = threadIdx.x;
      watch(l);
      uint32_t words[16];
      for (unsigned r = 0; r < 16; ++r) words[r] = 0xcafe0000u + 16 * l + r;
      emu::warp_op(suspended, words, 16);
    });
  } else {
    invoke(0, site == after, invalid, grid_context);
  }
  std::_Exit(16);
}
}  // namespace

// Observe the refusal synchronously before the real abort. No signal handler or recovery.
extern "C" [[noreturn]] void __real_abort();
extern "C" [[noreturn]] void __wrap_abort() {
  if (armed) {
    if (mprotect(bank, sizeof(Bank), PROT_READ) || std::memcmp(bank, &original, sizeof original)) std::_Exit(10);
    if (emu::launch_count() != (site == before ? 0u : 1u)) std::_Exit(17);
    if (site == before || site == after) {
      if (emu::B.cur) std::_Exit(18);
    } else if (site == callback) {
      const auto* f = emu::B.cur;
      if (!f || f->state != emu::WARP || f->fn != suspended || &f->lane != seen[31]) std::_Exit(19);
    }
    for (unsigned l = 0; l < 32 && (site == running || site == callback); ++l) {
      if (!seen[l]) std::_Exit(11);
      if (site == callback)
        for (unsigned r = 0; r < 16; ++r)
          if (seen[l]->in[r] != 0xcafe0000u + 16 * l + r) std::_Exit(20);
      for (unsigned r = 0; r < 4; ++r)
        if (seen[l]->out[r] != sentinel + 4 * l + r) std::_Exit(12);
    }
    std::fputs("mxf4 test: intact\n", stderr);
    std::fflush(stderr);
  }
  __real_abort();
}

int refusals(const char* name) {
  emu::require_build();
  if (!std::strncmp(name, "before-", 7)) site = before;
  if (!std::strncmp(name, "after-", 6)) site = after;
  if (!std::strncmp(name, "callback-", 9)) site = callback;
  if (site != running) {
    const char* kind = std::strchr(name, '-') + 1;
    if (!std::strcmp(kind, "valid")) context(false, false);
    if (!std::strcmp(kind, "mode")) context(true, false);
    if (!std::strcmp(kind, "grid")) {
      grid_context = true;
      context(false, true);
    }
    if (!std::strcmp(kind, "unread")) context(false, true);
    return 2;
  }
  const bool missing = !std::strcmp(name, "missing");
  const bool grid = !std::strcmp(name, "grid-selectors");
  const bool legacy = !std::strcmp(name, "grid-legacy");
  const bool mixed = !std::strcmp(name, "mixed");
  const bool disagree = !std::strcmp(name, "disagree");
  const bool poison = !std::strcmp(name, "poison");
  if (grid || legacy) p1::emu_rounding = 0;
  else if (missing || mixed || disagree || poison || !std::strcmp(name, "256")) p1::emu_rounding = 256;
  else if (!std::strcmp(name, "257")) p1::emu_rounding = 257;
  else if (!std::strcmp(name, "65536")) p1::emu_rounding = 65536;
  else if (!std::strcmp(name, "65537")) p1::emu_rounding = 65537;
  else if (!std::strcmp(name, "-256")) p1::emu_rounding = -256;
  else return 2;
  prepare();
  emu::run_grid(1, 32, 0, [&] {
    const unsigned l = threadIdx.x;
    watch(l);
    if (missing && l == 7) return;
    if (disagree) p1::emu_rounding = l == 7 ? 1 : 256;
    invoke(l, (mixed || grid) ? l == 7 : p1::emu_rounding >= 65536, poison, grid || (legacy && l == 7));
  });
  return 13;
}

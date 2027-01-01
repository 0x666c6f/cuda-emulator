// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_ADDRESS_SPACES
#include "cuda_builtins.h"
#include "ptx_traps.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Word = __int128;
using Half = unsigned long long;
constexpr Word wide(Half low, Half high) {
  return (Word(high) << 64) | Word(low);
}

constexpr Half lo = 0x76543210fedcba98ull;
constexpr Half hi = 0x0123456789abcdefull;
constexpr Word token = wide(lo, hi);
constexpr Word left = wide(0x1122334455667788ull, 0x99aabbccddeeff00ull);
constexpr Word right = wide(0xfedcba9876543210ull, 0x55aa55aa33cc33ccull);

struct alignas(16) Layout {
  Word before;
  Word slot;
  Word after;
  unsigned payload;
};

struct alignas(16) Record {
  Word before;
  Word initial;
  Word observed;
  Word final;
  Word after;
  unsigned payload_before;
  unsigned observed_payload;
  unsigned final_payload;
  unsigned completed;
  unsigned space;
  unsigned residue;
};

Word explicit_acquire(const Word* ptr) {
  Word value;
  const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("ld.acquire.cta.shared::cta.b128 %0, [%1];" : "=q"(value) : "r"(addr) : "memory");
  return value;
}

void explicit_release(Word* ptr, Word value) {
  const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("st.release.cta.shared::cta.b128 [%0], %1;" :: "r"(addr), "q"(value) : "memory");
}

Word generic_acquire(const Word* ptr) {
  Word value;
  asm volatile("ld.acquire.cta.b128 %0, [%1];" : "=q"(value) : "l"(ptr) : "memory");
  return value;
}

void generic_release(Word* ptr, Word value) {
  asm volatile("st.release.cta.b128 [%0], %1;" :: "l"(ptr), "q"(value) : "memory");
}

void replay(Record* record, unsigned mode) {
  auto& state = *reinterpret_cast<Layout*>(emu::B.sm);
  if (threadIdx.x == 0) {
    state.before = left;
    state.slot = mode == 0 ? token : 0;
    state.after = right;
    state.payload = mode == 0 ? 417u : 0u;
    record->initial = state.slot;
    record->payload_before = state.payload;
    record->space = unsigned(__isShared(&state.slot));
    record->residue = static_cast<unsigned>(__cvta_generic_to_shared(&state.slot)) & 15;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (mode == 0) {
      record->observed = explicit_acquire(&state.slot);
      record->observed_payload = state.payload;
      record->completed = 1;
    } else if (mode == 1) {
      explicit_release(&state.slot, token);
      record->completed = 1;
    } else {
      Word value;
      do {
        value = mode == 3 ? generic_acquire(&state.slot) : explicit_acquire(&state.slot);
      } while (!Half(value));
      record->observed = value;
      record->observed_payload = state.payload;
      record->completed = Half(value) != 0;
    }
  } else if (threadIdx.x == 32 && mode >= 2) {
    state.payload = 417;
    if (mode == 3) generic_release(&state.slot, token);
    else explicit_release(&state.slot, token);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    record->before = state.before;
    record->final = state.slot;
    record->after = state.after;
    record->final_payload = state.payload;
  }
}

alignas(128) unsigned char shared[8192];

void emit(unsigned mode, const Record& r) {
  std::printf("%u", mode);
  for (Word value : {r.before, r.initial, r.observed, r.final, r.after})
    std::printf(" %016llx %016llx", Half(value), Half(static_cast<unsigned __int128>(value) >> 64));
  std::printf(" %u %u %u %u %u %u\n", r.payload_before, r.observed_payload, r.final_payload,
              r.completed, r.space, r.residue);
}

int main(int argc, char** argv) {
  emu::shared_region(shared, sizeof shared);
  emu::device_shared_addresses(true);
  const unsigned first = argc == 2 ? std::strtoul(argv[1], nullptr, 10) : 0;
  const unsigned end = argc == 2 ? first + 1 : 4;
  for (unsigned mode = first; mode < end; ++mode) {
    Record record{};
    emu::run_grid(1, 64, sizeof(Layout), [&] { replay(&record, mode); });
    emit(mode, record);
  }
  return 0;
}

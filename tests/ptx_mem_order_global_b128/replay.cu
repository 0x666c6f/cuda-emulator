// SPDX-License-Identifier: Apache-2.0
#include "cuda_builtins.h"
#include "ptx_traps.h"
#include <cstdio>
#include <cstring>

using Word = __int128;
constexpr Word token = (Word(0x0123456789abcdefull) << 64) | Word(0x76543210fedcba98ull);
constexpr Word before = (Word(0x99aabbccddeeff00ull) << 64) | Word(0x1122334455667788ull);
constexpr Word after = (Word(0x55aa55aa33cc33ccull) << 64) | Word(0xfedcba9876543210ull);
alignas(16) Word slots[3];
alignas(128) unsigned char shared[8192];
unsigned payload;
unsigned observed;
Word result;

void publish(Word* ptr, bool explicit_space) {
  if (explicit_space)
    asm volatile("st.release.gpu.global.b128 [%0], %1;" :: "l"(ptr), "q"(token) : "memory");
  else
    asm volatile("st.release.gpu.b128 [%0], %1;" :: "l"(ptr), "q"(token) : "memory");
}

Word read(const Word* ptr, bool explicit_space) {
  Word out;
  if (explicit_space)
    asm volatile("ld.acquire.gpu.global.b128 %0, [%1];" : "=q"(out) : "l"(ptr) : "memory");
  else
    asm volatile("ld.acquire.gpu.b128 %0, [%1];" : "=q"(out) : "l"(ptr) : "memory");
  return out;
}

void emit(unsigned mode, const Word* words, unsigned provenance) {
  const auto lo = [](Word x) { return static_cast<unsigned long long>(x); };
  const auto hi = [](Word x) { return static_cast<unsigned long long>(static_cast<unsigned __int128>(x) >> 64); };
  std::printf("%u %016llx %016llx %016llx %016llx %u %u %016llx %016llx %016llx %016llx %u\n",
              mode, lo(result), hi(result), lo(words[1]), hi(words[1]), payload, observed,
              lo(words[0]), hi(words[0]), lo(words[2]), hi(words[2]), provenance);
}

int main(int argc, char** argv) {
  emu::shared_region(shared, sizeof shared);
  if (argc == 2) {
    const bool wrong_space = !std::strcmp(argv[1], "wrong-space-load");
    emu::run_grid(1, 32, 64, [&] {
      if (threadIdx.x != 0) return;
      auto* words = reinterpret_cast<Word*>(emu::B.sm);
      words[0] = before;
      words[2] = after;
      publish(words + 1, false);
      result = read(words + 1, wrong_space);
      emit(4, words, emu::in_shared(words + 1) ? 2 : 0);
    });
    return 0;
  }
  for (bool explicit_space : {false, true}) {
    slots[0] = before;
    slots[1] = 0;
    slots[2] = after;
    payload = observed = 0;
    result = 0;
    emu::run_grid(1, 64, 0, [&] {
      if (threadIdx.x == 0) {
        while (!(result = read(slots + 1, explicit_space))) {}
        observed = payload;
      } else if (threadIdx.x == 32) {
        payload = 417;
        publish(slots + 1, explicit_space);
      }
    });
    emit(explicit_space ? 0 : 1, slots, 1);
  }
  return 0;
}

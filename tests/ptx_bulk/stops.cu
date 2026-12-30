// SPDX-License-Identifier: Apache-2.0
// What must stop with a message, and what must not. The emulator alone. stops NUMBER, linked with the race check or without.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"

typedef uint32_t U;
alignas(128) static unsigned char global_[4096];
#define AT(P) ((U)__cvta_generic_to_shared(P))
#define EXPECT(WORD, N) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(AT(WORD)), "r"((U)(N)) : "memory")
#define BRING(TO, FROM, N, WORD) asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(AT(TO)), "l"(FROM), "r"((U)(N)), "r"(AT(WORD)) : "memory")
#define OUT(TO, FROM, N) asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" : : "l"(TO), "r"(AT(FROM)), "r"((U)(N)) : "memory")
#define COMMIT asm volatile("cp.async.bulk.commit_group;" : : : "memory")

static void wait(unsigned char* word, U parity) {
  for (U yes = 0; !yes;)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(AT(word)), "r"(parity) : "memory");
}

static void one(int number) {
  unsigned char *const word = emu::B.sm, *const s = word + 128;
  const U t = threadIdx.x;
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(AT(word)) : "memory");
  __syncthreads();
  U sum = 0;
  if (number == 0 || number == 1 || number == 23) {  // the whole warp reads what one lane brings: after the wait, before it behind a block barrier, or before it
    if (!t) { EXPECT(word, 512); BRING(s, global_, 512, word); }
    if (number == 0) wait(word, 0);
    if (number == 1) __syncthreads();
    for (U i = 0; i < 4; i++) sum += *(volatile U*)(s + 16 * t + 4 * i);
    if (number != 0) wait(word, 0);
    *(U*)(global_ + 2048 + 4 * t) = sum;
    return;
  }
  if (t) return;
  U a = AT(word);
  switch (number) {
    case 2: EXPECT(word, 24); BRING(s, global_, 24, word); break;
    case 3: EXPECT(word, 32); BRING(s + 8, global_, 32, word); break;
    case 4: EXPECT(word, 32); BRING(s, global_ + 8, 32, word); break;
    case 5: EXPECT(word, 32); BRING(s, s + 64, 32, word); break;
    case 6: EXPECT(word, 32); BRING(s + 800, global_, 1024, word); break;
    case 7: asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], 32, [%2], %3;" : : "r"(AT(s)), "l"(global_), "r"(a), "h"((uint16_t)2) : "memory"); break;
    case 8: BRING(s, global_, 32, s + 64); break;
    case 9: asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], 1048575;" : : "r"(a) : "memory"); asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], 1;" : : "r"(a) : "memory"); break;
    case 10: asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 2;" : : "r"(a) : "memory"); break;
    case 11: EXPECT(word, 48); BRING(s, global_, 32, word); wait(word, 0); break;
    case 12: OUT(global_ + 1024, s, 32); COMMIT; break;
    case 13: OUT(global_ + 1024, s, 32); asm volatile("cp.async.bulk.wait_group 0;" : : : "memory"); break;  // of no committed group
    case 14: EXPECT(word, 32); BRING(s, global_, 32, word); asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(a) : "memory"); break;
    case 15: asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [%0], [%1], 32, 16, 0, [%2];" : : "r"(AT(s)), "l"(global_), "r"(a) : "memory"); break;
    case 16: OUT(s + 512, s, 32); break;
    case 17: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0+4], %1, [%2];" : : "r"(AT(s)), "l"(uint64_t(5)), "r"(a) : "memory"); break;
    case 18: OUT(global_ + 1024, s, 32); COMMIT; asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory"); break;  // what was read is still written
    case 19: EXPECT(word, 32); BRING(s, global_, 32, word); break;  // nobody waits, and it comes all the same
    case 22: EXPECT(word, 4); asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];" : : "r"(AT(s)), "r"(U(5)), "r"(a) : "memory"); wait(word, 0); break;
    case 20: EXPECT(word, 0); BRING(s, global_, 0, word); wait(word, 0); break;
    case 21: EXPECT(word, 16); asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [%0], [%1], 16, 3, 2, [%2];" : : "r"(AT(s)), "l"(global_), "r"(a) : "memory"); wait(word, 0);
             for (U i = 0; i < 16; i++) if (s[i] != (i < 3 || i > 13 ? 0xA5 : global_[i])) emu::stop("not what ignore_oob gives"); break;
  }
}

int main(int, char** argv) {
  alignas(128) static unsigned char region[1 << 14];
  for (U i = 0; i < 1024; i++) global_[i] = (unsigned char)(i * 5 + 1);
  emu::shared_region(region, sizeof region);
  const int number = atoi(argv[1]);
  emu::run_grid(1, 32, 1024, [=] { one(number); });
  if (number == 18 && global_[1024] != 0xCD) return 3;
  if (number == 19 && memcmp(region + 128, global_, 32)) return 4;
  puts("done");
}

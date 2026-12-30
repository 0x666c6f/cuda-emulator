// SPDX-License-Identifier: Apache-2.0
// Release and acquire under the race check, with the compiler's own atomics: which of them put a plain store before a plain load, by the rules of C++. No claim about a device's order or time.
// check.cpp: how many cases. check.cpp N: the N-th one, which ends with "fine" or stops.
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {
#define T threadIdx.x
#define BX blockIdx.x
alignas(128) uint8_t region[64 + 4096];
alignas(128) uint32_t g[64];  // g[0], g[1] flags, g[8] data
volatile uint32_t sink;
constexpr int X = __ATOMIC_RELAXED, A = __ATOMIC_ACQUIRE, C = __ATOMIC_CONSUME, R = __ATOMIC_RELEASE, AR = __ATOMIC_ACQ_REL, SC = __ATOMIC_SEQ_CST;
/* One warp after the other, as the order is `ascending`: what a warp does, those behind it find. */
#define LANE(w) if (T == 32u * (w))
#define DATA g[8]

template <int Store, int Load> void store_load() {
  LANE(0) DATA = 7, __atomic_store_n(g, 1u, Store);
  LANE(1) { if (__atomic_load_n(g, Load) != 1) emu::stop("order"); sink = DATA; }
}
// The word is updated by a lane between them
template <int Middle> void through_update() {
  LANE(0) DATA = 7, __atomic_store_n(g, 1u, R);
  LANE(1) __atomic_fetch_add(g, 1u, Middle);
  LANE(2) { if (__atomic_load_n(g, A) != 2) emu::stop("order"); sink = DATA; }
}
template <int Middle> void through_store() {
  LANE(0) DATA = 7, __atomic_store_n(g, 1u, R);
  LANE(1) __atomic_store_n(g, 2u, Middle);
  LANE(2) { if (__atomic_load_n(g, A) != 2) emu::stop("order"); sink = DATA; }
}
// Two words: the lane between them has to acquire and release
template <int Load, int Store> void hand_on() {
  LANE(0) DATA = 7, __atomic_store_n(g, 1u, R);
  LANE(1) { sink = __atomic_load_n(g, Load); __atomic_store_n(g + 1, 1u, Store); }
  LANE(2) { if (__atomic_load_n(g + 1, A) != 1) emu::stop("order"); sink = DATA; }
}
template <int Before, int Behind> void std_fences() {
  LANE(0) { DATA = 7; __atomic_thread_fence(Before); __atomic_store_n(g, 1u, X); }
  LANE(1) { sink = __atomic_load_n(g, X); __atomic_thread_fence(Behind); sink = DATA; }
}
template <int Success, int Failure, uint32_t Expected> void swap() {
  LANE(0) DATA = 7, __atomic_store_n(g, 1u, R);
  LANE(1) { uint32_t old = Expected; __atomic_compare_exchange_n(g, &old, 5u, T & 64, Success, Failure); sink = DATA; }
}
template <class W, int Order> void widths() {
  W* const w = (W*)g;
  LANE(0) DATA = 7, __atomic_exchange_n(w, W(1), Order);
  LANE(1) { __atomic_fetch_sub(w, W(1), Order); __atomic_fetch_or(w, W(6), X); __atomic_fetch_and(w, W(3), X); __atomic_fetch_xor(w, W(1), X); __atomic_fetch_nand(w, W(1), X); }
  LANE(2) { if (__atomic_load_n(w, A) != W(~W(1))) emu::stop("value"); sink = DATA; }
}
template <int Store> void late() {  // the publisher releases before it writes
  LANE(0) __atomic_store_n(g, 1u, Store), DATA = 7;
  LANE(1) { sink = __atomic_load_n(g, A); sink = DATA; }
}
template <int Store, int Load> void other_block() {
  if (BX == 0 && T == 0) DATA = 7, __atomic_store_n(g, 1u, Store);
  if (BX == 1 && T == 5) { sink = __atomic_load_n(g, Load); sink = DATA; }
}
template <int Store, int Load> void in_shared() {
  uint32_t* const s = (uint32_t*)region;
  LANE(0) s[8] = 7, __atomic_store_n(s, 1u, Store);
  LANE(1) { sink = __atomic_load_n(s, Load); sink = s[8]; }
}

struct Case { const char* name; bool race; uint32_t blocks; void (*kernel)(); };
const Case cases[] = {
    {"release, acquire", false, 1, store_load<R, A>}, {"release, consume", false, 1, store_load<R, C>}, {"seq_cst twice", false, 1, store_load<SC, SC>},
    {"relaxed, acquire", true, 1, store_load<X, A>}, {"release, relaxed", true, 1, store_load<R, X>}, {"relaxed twice", true, 1, store_load<X, X>},
    {"in shared memory", false, 1, in_shared<R, A>}, {"in shared memory, relaxed", true, 1, in_shared<X, A>},
    {"from block to block", false, 2, other_block<R, A>}, {"from block to block, relaxed", true, 2, other_block<R, X>},
    {"release before the write", true, 1, late<R>}, {"seq_cst before the write", true, 1, late<SC>},
    {"an update between", false, 1, through_update<X>}, {"an acquiring update between", false, 1, through_update<A>},
    {"a store between", true, 1, through_store<X>}, {"a releasing store between, of a lane that has not acquired", true, 1, through_store<R>},
    {"handed on", false, 1, hand_on<A, R>}, {"handed on without the acquire", true, 1, hand_on<X, R>}, {"handed on without the release", true, 1, hand_on<A, X>},
    {"C++ fences", false, 1, std_fences<R, A>}, {"C++ fences, acq_rel", false, 1, std_fences<AR, AR>}, {"an acquire fence in the place of the release", true, 1, std_fences<A, A>},
    {"a release fence in the place of the acquire", true, 1, std_fences<R, R>}, {"a relaxed fence is none", true, 1, std_fences<R, X>},
    {"fence, then acquire", false, 1, [] { LANE(0) { DATA = 7; __atomic_thread_fence(R); __atomic_store_n(g, 1u, X); } LANE(1) { sink = __atomic_load_n(g, A); sink = DATA; } }},
    {"release, then fence", false, 1, [] { LANE(0) DATA = 7, __atomic_store_n(g, 1u, R); LANE(1) { sink = __atomic_load_n(g, X); __atomic_thread_fence(A); sink = DATA; } }},
    {"release, then __threadfence_block", false, 1, [] { LANE(0) DATA = 7, __atomic_store_n(g, 1u, R); LANE(1) { sink = __atomic_load_n(g, X); __threadfence_block(); sink = DATA; } }},
    {"release, then __threadfence_block of another block", true, 2, [] { if (!BX && !T) DATA = 7, __atomic_store_n(g, 1u, R); if (BX && !T) { sink = __atomic_load_n(g, X); __threadfence_block(); sink = DATA; } }},
    {"__threadfence_block, then acquire", false, 1, [] { LANE(0) { DATA = 7; __threadfence_block(); atomicAdd(g, 1u); } LANE(1) { sink = __atomic_load_n(g, A); sink = DATA; } }},
    {"__threadfence_block, then acquire of another block", true, 2, [] { if (!BX && !T) { DATA = 7; __threadfence_block(); atomicAdd(g, 1u); } if (BX && !T) { sink = __atomic_load_n(g, A); sink = DATA; } }},
    {"fence, a store of another lane, then acquire", true, 1, [] { LANE(0) { DATA = 7; __atomic_thread_fence(R); __atomic_store_n(g, 1u, X); } LANE(1) __atomic_store_n(g, 2u, X); LANE(2) { sink = __atomic_load_n(g, A); sink = DATA; } }},
    {"a swap that acquires", false, 1, swap<A, X, 1>}, {"a swap that fails, and acquires then", false, 1, swap<A, A, 3>}, {"a swap that fails, relaxed then", true, 1, swap<A, X, 3>}, {"a relaxed swap", true, 1, swap<X, X, 1>},
    {"8 bits", false, 1, widths<uint8_t, AR>}, {"16 bits", false, 1, widths<uint16_t, AR>}, {"32 bits", false, 1, widths<uint32_t, AR>}, {"64 bits", false, 1, widths<uint64_t, AR>}, {"64 bits, relaxed", true, 1, widths<uint64_t, X>},
    {"a store does not see the updates before it", true, 1, [] { LANE(0) __atomic_fetch_add(g, 1u, R); LANE(1) { __atomic_store_n(g, 2u, X); g[0] = 3; } }},
    {"two stores, then written by the lane of the second", true, 1, [] { LANE(0) __atomic_store_n(g, 1u, R); LANE(1) { __atomic_store_n(g, 2u, R); g[0] = 3; } }},
    {"a word that all have counted, then written", false, 1, [] { if (T < 64) __atomic_fetch_add(g, 1u, AR); LANE(2) { if (__atomic_load_n(g, A) != 64) emu::stop("order"); g[0] = 0; } }},
    {"fence, then acquire in another block", false, 2, [] { if (!BX && !T) { DATA = 7; __atomic_thread_fence(R); __atomic_store_n(g, 1u, X); } if (BX && !T) { sink = __atomic_load_n(g, A); sink = DATA; } }},
};
}  // namespace

int main(int argc, char** argv) {
  constexpr int n = sizeof cases / sizeof *cases;
  if (argc < 2) {
    for (const Case& c : cases) printf("%d %s\n", c.race, c.name);
    return 0;
  }
  const Case& c = cases[atoi(argv[1]) % n];
  memset(g, 0, sizeof g);
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  emu::run_grid(c.blocks, 96, 64, c.kernel);
  puts("fine");
}

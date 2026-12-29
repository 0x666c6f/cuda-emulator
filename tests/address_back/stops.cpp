// SPDX-License-Identifier: Apache-2.0
// What must stop: a number of another block, of another lane or of another memory, and a vote by its old name in a wrong place. stops CASE
#include "cuda_builtins.h"

#include <stdio.h>
#include <string.h>

alignas(128) thread_local unsigned char region[8192];
static size_t kept[64];
static uint32_t global_word;
static volatile uintptr_t sink;

static void one(const char* name, void (*kernel)(), uint32_t blocks = 1, uint32_t together = 0) {
  const auto ready = [] { emu::shared_region(region, sizeof region); };
  ready();
  if (together) emu::blocks_together(together, ready);
  if (blocks) emu::run_grid(blocks, 32, 256, kernel);
  else kernel();
  printf("%s ends\n", name);
}
template <bool LOW> static size_t cut(size_t number) { return LOW ? uint32_t(number) : number; }

int main(int argc, char** argv) {
  const char* const which = argc > 1 ? argv[1] : "";
#define CASE(NAME, ...) if (!strcmp(which, NAME)) return one(NAME, __VA_ARGS__), 0;
#define TO(MEMORY, NUMBER) sink = uintptr_t(__cvta_##MEMORY##_to_generic(NUMBER))
#define BLOCKS(NAME, CUT, PLACE)                                                     \
  CASE(NAME, [] {                                                                    \
    __shared__ int s[4];                                                             \
    if (blockIdx.x == 0) kept[threadIdx.x] = __cvta_generic_to_shared(PLACE);        \
    __threadfence();                                                                 \
    while (!*(volatile size_t*)&kept[threadIdx.x]) __syncthreads();                  \
    if (blockIdx.x == 1) TO(shared, CUT(kept[threadIdx.x]));                         \
  }, 2, 2)
  BLOCKS("variable of another block", cut<false>, s)
  BLOCKS("variable of another block, low", cut<true>, s)
  BLOCKS("launch memory of another block", cut<false>, region)
  BLOCKS("launch memory of another block, low", cut<true>, region)
#define LANES(NAME, CUT)                                                             \
  CASE(NAME, [] {                                                                    \
    int own[4];                                                                      \
    kept[threadIdx.x] = __cvta_generic_to_local(own);                                \
    __syncthreads();                                                                 \
    TO(local, CUT(kept[threadIdx.x ^ 1]));                                           \
    sink = own[threadIdx.x % 4];                                                     \
  })
  LANES("local of another lane", cut<false>)
  LANES("local of another lane, low", cut<true>)
  CASE("shared from global", [] { TO(shared, __cvta_generic_to_global(&global_word)); })
  CASE("shared from local", [] { int own; TO(shared, __cvta_generic_to_local(&own)); })
  CASE("shared from 0", [] { TO(shared, 0); })
  CASE("shared behind the launch", [] { TO(shared, __cvta_generic_to_shared(region) + 257); })
  CASE("local from global", [] { TO(local, __cvta_generic_to_global(&global_word)); })
  CASE("local from shared", [] { TO(local, __cvta_generic_to_shared(region)); })
  CASE("global from shared", [] { TO(global, __cvta_generic_to_shared(region)); })
  CASE("global from a variable", [] { __shared__ int s; TO(global, __cvta_generic_to_shared(&s)); })
  CASE("global from local", [] { int own; TO(global, __cvta_generic_to_local(&own)); })
  CASE("to local of global", [] { sink = __cvta_generic_to_local(&global_word); })
  CASE("to local of shared", [] { sink = __cvta_generic_to_local(region); })
  CASE("shared on the host", [] { TO(shared, __cvta_generic_to_shared(region)); }, 0)
  CASE("local on the host", [] { TO(local, 4096); }, 0)
  CASE("global on the host", [] { TO(global, 4096); }, 0)
  CASE("count on the host", [] { sink = syncthreads_count(true); }, 0)
  CASE("and on the host", [] { sink = syncthreads_and(true); }, 0)
  CASE("or on the host", [] { sink = syncthreads_or(true); }, 0)
  CASE("two places", [] { if (threadIdx.x) sink = syncthreads_or(true); else sink = syncthreads_or(true); })
  CASE("two votes", [] { if (threadIdx.x) sink = syncthreads_and(true); else sink = syncthreads_count(true); })
  CASE("one is missing", [] { if (threadIdx.x) sink = syncthreads_count(true); })
  CASE("control", [] {
    __shared__ int s[4];
    int own[4];
    TO(shared, __cvta_generic_to_shared(region) + 256), TO(shared, uint32_t(__cvta_generic_to_shared(s)));
    TO(local, __cvta_generic_to_local(own + 4)), TO(global, __cvta_generic_to_global(&global_word)), TO(global, 0);
    sink = syncthreads_count(true) + syncthreads_and(true) + syncthreads_or(true);
  })
  return 9;
}

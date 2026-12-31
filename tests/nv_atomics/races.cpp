// SPDX-License-Identifier: Apache-2.0
// The orders and scopes of the __nv_atomic functions under the race check, and the calls that stop. Synthetic, on the CPU: no claim about a device's order or time.
#include "shared_races.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define ME blockIdx.x
alignas(128) thread_local uint8_t region[8192];
alignas(128) uint64_t g[64];
volatile uint32_t sink;
const char kRace[] = "a data race in global memory", kShared[] = "a data race in shared memory";
const char* const kOrder[] = {"relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"};
const char* const kScope[] = {"thread", "block", "cluster", "device", "system"};
constexpr bool releases(int o) { return o >= __NV_ATOMIC_RELEASE; }
constexpr bool acquires(int o) { return o != __NV_ATOMIC_RELAXED && o != __NV_ATOMIC_RELEASE; }
constexpr bool loads(int o) { return o != __NV_ATOMIC_RELEASE && o != __NV_ATOMIC_ACQ_REL; }
constexpr bool stores(int o) { return o == __NV_ATOMIC_RELAXED || o == __NV_ATOMIC_RELEASE || o == __NV_ATOMIC_SEQ_CST; }

void together(uint32_t blocks) { emu::blocks_together(blocks, [] { emu::shared_region(region, sizeof region); }); }
// One access of each kind, on 1 to 16 bytes. The word is 0 or has been made 1, 2 or 3 by the others.
const char* const kKinds[] = {"fetch_add", "xor of 8 bits", "exchange of 128 bits", "load", "store", "load of 128 bits", "store of 128 bits", "compare_exchange", "failed compare_exchange", "min on double"};
constexpr int kKindsN = sizeof kKinds / sizeof *kKinds;
typedef unsigned __int128 Big;
int size_of(int kind) { return kind == 1 ? 1 : kind == 2 || kind == 5 || kind == 6 ? 16 : kind == 9 ? 8 : 4; }
bool has(int kind, int order) { return kind == 3 || kind == 5 ? loads(order) : kind == 4 || kind == 6 ? stores(order) : true; }
void access(int kind, int order, int scope, void* p) {
  int unlike = -1, zero = 0;
  switch (kind) {
    case 0: __nv_atomic_fetch_add((int*)p, 1, order, scope); break;
    case 1: __nv_atomic_xor((unsigned char*)p, 1, order, scope); break;
    case 2: __nv_atomic_exchange_n((Big*)p, 1, order, scope); break;
    case 3: sink = __nv_atomic_load_n((int*)p, order, scope); break;
    case 4: __nv_atomic_store_n((int*)p, 1, order, scope); break;
    case 5: sink = unsigned(__nv_atomic_load_n((Big*)p, order, scope)); break;
    case 6: __nv_atomic_store_n((Big*)p, 1, order, scope); break;
    case 7: __nv_atomic_compare_exchange_n((int*)p, &zero, 1, false, order, 0, scope); break;
    case 8: __nv_atomic_compare_exchange_n((int*)p, &unlike, 1, false, order, 0, scope); break;
    case 9: __nv_atomic_min((double*)p, -1.0, order, scope); break;
  }
}
bool only_reads(int kind) { return kind == 3 || kind == 5 || kind == 8; }

// Lane 0 writes a word and then the flag. Lane 40 of the same block, or of the next one, reads the flag and then the word.
struct Message {
  int writer, write_order, reader, read_order, scope;
  int first_fence = 0, second_fence = 0;  // 0: none
  bool other_block = false;
};
void message(Message m) {
  emu::run_grid(2, 64, 128, [m] {
    if (!ME && !T) {
      g[8] = 7;
      if (m.first_fence) __nv_atomic_thread_fence(m.first_fence, m.scope);
      access(m.writer, m.write_order, __NV_THREAD_SCOPE_DEVICE, g);
    }
    if (ME == m.other_block && T == 40) {
      access(m.reader, m.read_order, __NV_THREAD_SCOPE_DEVICE, g);
      if (m.second_fence) __nv_atomic_thread_fence(m.second_fence, m.scope);
      sink = unsigned(g[8]);
    }
  });
}
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);

  // Scopes: blocks that are no cluster, blocks of one cluster, and of two. A word that nobody writes has no race, and each kind meets itself and a fetch_add of the device.
  for (int kind = 0; kind < kKindsN; ++kind)
    for (int scope = 0; scope < 5; ++scope) {
      const std::string name = std::string(kKinds[kind]) + ", scope " + kScope[scope];
      const bool cluster = scope >= __NV_THREAD_SCOPE_CLUSTER, device = scope >= __NV_THREAD_SCOPE_DEVICE;
      const auto all = [=] { access(kind, __NV_ATOMIC_RELAXED, scope, g); };
      one(name + ", in a block", nullptr, [=] { emu::run_grid(1, 64, 128, all); });
      one(name + ", in two blocks", device || only_reads(kind) ? nullptr : kRace, [=] { emu::run_grid(2, 32, 128, all); });
      one(name + ", in a cluster", cluster || only_reads(kind) ? nullptr : kRace, [=] { together(2); emu::run_grid(2, 32, 2, 128, all); });
      one(name + ", in two clusters", device || only_reads(kind) ? nullptr : kRace, [=] { together(4); emu::run_grid(4, 32, 2, 128, all); });
      if (size_of(kind) != 4) continue;
      for (int first = 0; first < 2; ++first)
        one(name + (first ? ", before" : ", behind") + " one of the device in another block", device ? nullptr : kRace, [=] {
          emu::run_grid(2, 32, 128, [=] { if (!T) ME == first ? access(0, 0, __NV_THREAD_SCOPE_DEVICE, g) : access(kind, 0, scope, g); });
        });
    }
  one("the scope is not that of the next access", nullptr, [] {
    together(4);
    emu::run_grid(4, 32, 2, 128, [] {
      if (T) return;
      access(0, 0, __NV_THREAD_SCOPE_CLUSTER, (int*)g + 8 + ME / 2), access(0, 0, __NV_THREAD_SCOPE_DEVICE, g);
      access(2, 0, __NV_THREAD_SCOPE_BLOCK, g + 16 + 2 * ME), access(2, 0, __NV_THREAD_SCOPE_DEVICE, g + 32);
    });
  });
  one("a plain read beside it", kRace, [] { emu::run_grid(1, 64, 128, [] { if (!T) access(0, 5, 4, g); if (T == 40) sink = unsigned(g[0]); }); });
  one("a store of the same word", kShared, [] { emu::run_grid(1, 64, 128, [] { if (!T) *(int*)region = 1; if (T == 40) access(0, 5, 4, region); }); });

  // Orders: every pair, by each kind that writes and each that reads the same bytes.
  for (const auto& [writer, reader] : {std::pair<int, int>{4, 3}, {0, 0}, {4, 0}, {0, 3}, {7, 8}, {2, 5}, {6, 5}, {6, 2}})
    for (int w = 0; w < 6; ++w)
      for (int r = 0; r < 6; ++r) {
        if (!has(writer, w) || !has(reader, r)) continue;
        for (const bool other : {false, true})
          one(std::string(kKinds[writer]) + " " + kOrder[w] + ", " + kKinds[reader] + " " + kOrder[r] + (other ? ", two blocks" : ""), releases(w) && acquires(r) ? nullptr : kRace,
              [=] { message({writer, w, reader, r, 3, 0, 0, other}); });
      }
  // Fences around relaxed accesses, of every order and scope.
  for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b)
      for (int scope = 0; scope < 5; ++scope)
        for (const bool other : {false, true})
          one(std::string("fences ") + kOrder[a] + " and " + kOrder[b] + ", scope " + kScope[scope] + (other ? ", two blocks" : ""),
              a && b && releases(a) && acquires(b) && (!other || scope >= __NV_THREAD_SCOPE_DEVICE) ? nullptr : kRace, [=] { message({4, 0, 3, 0, scope, a, b, other}); });
  // The order of a compare_exchange that fails: the two together.
  for (int fail = 0; fail < 6; ++fail) {
    if (!loads(fail)) continue;
    one(std::string("a compare_exchange that fails, ") + kOrder[fail], acquires(fail) ? nullptr : kRace, [=] {
      emu::run_grid(1, 64, 128, [=] {
        if (!T) g[8] = 7, __nv_atomic_store_n((int*)g, 1, __NV_ATOMIC_RELEASE);
        int e = 5;
        if (T == 40) { if (__nv_atomic_compare_exchange_n((int*)g, &e, 6, true, __NV_ATOMIC_RELAXED, fail) || e != 1) emu::stop("not the old value"); sink = unsigned(g[8]); }
      });
    });
  }

  // `expected` is written each time, also by one that finds it. So another lane may not even read it at that time.
  for (const bool equal : {false, true})
    for (const bool barrier : {false, true})
      one(std::string("`expected` read by another lane, ") + (equal ? "equal" : "unlike") + (barrier ? ", behind a barrier" : ""), barrier ? nullptr : kShared, [=] {
        emu::run_grid(1, 64, 128, [=] {
          int* const e = (int*)region;
          if (T == 40) *e = equal ? 0 : 5;
          __syncthreads();
          if (!T) sink = *e;
          if (barrier) __syncthreads();
          if (T == 40) __nv_atomic_compare_exchange_n((int*)g, e, 6, false, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_SEQ_CST);
        });
      });

  // What stops.
  const auto lane = [](void (*call)()) { return [=] { emu::run_grid(1, 32, 128, call); }; };
  one("an order of 6", "__nv_atomic_add has an order that is none", lane([] { __nv_atomic_add((int*)g, 1, 6, 3); }));
  one("a scope of 5", "__nv_atomic_add has a scope that is none", lane([] { __nv_atomic_add((int*)g, 1, 0, 5); }));
  one("a load that releases", "__nv_atomic_load does not have this order", lane([] { sink = __nv_atomic_load_n((int*)g, __NV_ATOMIC_RELEASE, 3); }));
  one("a store that acquires", "__nv_atomic_store does not have this order", lane([] { __nv_atomic_store_n((int*)g, 1, __NV_ATOMIC_ACQUIRE, 3); }));
  one("a failure that releases", "__nv_atomic_compare_exchange does not have this order where it fails", lane([] { int e = 0; __nv_atomic_compare_exchange_n((int*)g, &e, 1, false, 0, __NV_ATOMIC_ACQ_REL, 3); }));
  one("a relaxed fence", "__nv_atomic_thread_fence does not have this order", lane([] { __nv_atomic_thread_fence(__NV_ATOMIC_RELAXED); }));
  one("a fence with a scope of 5", "__nv_atomic_thread_fence has a scope that is none", lane([] { __nv_atomic_thread_fence(__NV_ATOMIC_ACQ_REL, 5); }));
  one("8 bytes on 4", "__nv_atomic_load needs an aligned word", lane([] { sink = unsigned(__nv_atomic_load_n((uint64_t*)((int*)g + 1), 0, 3)); }));
  one("16 bytes on 8", "__nv_atomic_exchange needs an aligned word", lane([] { __nv_atomic_exchange_n((Big*)(g + 1), 1, 0, 3); }));
  one("no word", "__nv_atomic_or needs an aligned word", lane([] { __nv_atomic_or((int*)nullptr, 1, 0, 3); }));
  one("behind the shared memory", "__nv_atomic_add outside launch shared memory", lane([] { __nv_atomic_add((int*)(region + 128), 1, 0, 3); }));
  one("a variable of the lane", "__nv_atomic_add in local memory", lane([] { int own = 1; __nv_atomic_add(&own, 1, 0, 3); sink = own; }));
  one("no lane", "__nv_atomic_add outside a running fiber", [] { __nv_atomic_add((int*)g, 1, 0, 3); });
  one("a store to the weights", "__nv_atomic_store to read-only weights", [] { emu::weights(g, sizeof g); emu::run_grid(1, 32, 128, [] { __nv_atomic_store_n((int*)g, 1, 0, 3); }); });
  one("a load of the weights", nullptr, [] { emu::weights(g, sizeof g); emu::run_grid(1, 32, 128, [] { sink = __nv_atomic_load_n((int*)g, 0, 3); }); });
  return told();
}

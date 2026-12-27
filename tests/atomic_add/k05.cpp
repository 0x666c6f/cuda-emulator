// Compile the whole router. Only the logits_in select and fill routes can run here.
#include <type_traits>

#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <cuda_emu.h>

namespace {
alignas(128) thread_local uint32_t smem[32768], cnt_s[32768];
alignas(128) thread_local uint8_t sm[131072];  // gate rows, never launched
constexpr uint32_t rows = 10, experts = 4, routes = 2 * rows;
uint32_t* scratch;

void cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t stream) {
  if (!scratch || p != scratch || value || bytes != experts * 4 || stream) emu::stop("unexpected router clear");
  memset(p, 0, bytes);
}

template <class F, class... A>
void router_launch(SpkRt*, F, dim3, dim3, size_t, A...);
}  // namespace

#undef SPK_CUDA
#define SPK_CUDA(rt, call) call
#undef spk_launch
#define spk_launch router_launch
#include "k05_router.cu"
#undef spk_launch
#undef SPK_CUDA

SpkStatus spk_linear_launch(SpkRt*, const SpkLinearArgs*, const char*, bool, bool) { return SPK_E_UNSUPPORTED; }

namespace {
template <class F, class... A>
void router_launch(SpkRt* rt, F kernel, dim3 grid, dim3 block, size_t bytes, A... args) {
  if constexpr (std::is_same_v<F, decltype(&k_router_select)>) {
    if (kernel != k_router_select) emu::stop("unexpected router kernel");
    emu::shared_region(smem, sizeof smem);
  } else if constexpr (std::is_same_v<F, decltype(&k_router_fill)>) {
    if (kernel != k_router_fill) emu::stop("router gate requires logits_in");
    emu::shared_region(cnt_s, sizeof cnt_s);
  } else {
    emu::stop("router gate requires logits_in");
  }
  emu::launch(rt, kernel, grid, block, bytes, args...);
}

bool check(SpkRt* rt, uint32_t entry_rows, bool gate) {
  // All logits are zero. Bias ranks expert 3 then 1. Each gets exactly half.
  float bias[] = {0, 2, 1, 3}, logits[rows * experts] = {}, weights[routes + 2];
  memset(weights, 0x55, sizeof weights);
  int32_t ids[routes + 2];
  memset(ids, 0x55, sizeof ids);
  constexpr uint32_t limit = experts + 2, slots = experts * 32 + routes;
  constexpr uint32_t token = 1 + 2 * limit, slot = token + slots, weight = slot + slots;
  uint32_t storage[weight + slots + 2];
  memset(storage, 0xa5, sizeof storage);
  auto* g = storage + 1;
  scratch = g + weight + routes;
  SpkStepCtl ctl[2] = {};
  ctl[0].active_routes = 0xfffffffcu;
  ctl[1].active_routes = 11;
  SpkRouterArgs a = {};
  a.gate.n = experts;
  a.bias = bias;
  a.logits_in = logits;
  a.ids = ids + 1;
  a.weights = weights + 1;
  a.groups = g;
  a.ctl = ctl;
  a.routed_scale = 1;
  a.rows = rows;
  a.top_k = 2;
  a.entry_rows = entry_rows;
  if (gate) {
    a.logits_in = nullptr;
    a.logits = logits;
    a.gate.format = SPK_FMT_RAW_BF16;
    a.gate.dev = a.x = logits;
    a.gate.k = 1;
  }
  emu::weights(bias, sizeof bias);
  const auto result = spk_k_router_topk(rt, &a);
  emu::weights(nullptr, 0);
  scratch = nullptr;
  if (result != SPK_OK) return false;
  if (ctl[0].active_routes != (entry_rows ? 6u : 16u) || ctl[1].active_routes != (entry_rows ? 21u : 11u)) {
    fprintf(stderr, "K05: wrong active counts %u %u\n", ctl[0].active_routes, ctl[1].active_routes);
    return false;
  }
  uint32_t expected[weight + slots + 2];
  memset(expected, 0xa5, sizeof expected);
  auto* out = expected + 1;
  out[0] = 2;
  out[1] = 1;
  out[2] = 3;
  out[1 + limit] = out[2 + limit] = rows;
  for (uint32_t i = 0; i < experts; ++i) out[weight + routes + i] = i % 2 ? rows : 0;
  for (uint32_t i = 0; i < routes; ++i) {
    if (ids[1 + i] != (i % 2 ? 1 : 3) || emu::bits<uint32_t>(weights[1 + i]) != 0x3f000000u) return false;
    out[token + i] = i % rows;
    out[slot + i] = i < rows;
    out[weight + i] = 0x3f000000u;
  }
  return ids[0] == 0x55555555 && ids[routes + 1] == 0x55555555 &&
         emu::bits<uint32_t>(weights[0]) == 0x55555555u && emu::bits<uint32_t>(weights[routes + 1]) == 0x55555555u &&
         !memcmp(storage, expected, sizeof storage);
}
}  // namespace

int main(int argc, char**) {
  SpkRt* rt = emu::runtime(1);
  for (uint64_t seed : {1ull, 2ull, 3ull}) {
    emu::B.rng = seed;
    if (!check(rt, 0, argc > 1) || !check(rt, 5, false)) return 1;
  }
  puts("K05: select + fill, 10 rows x 2, aggregate and per-entry counts, 3 seeds");
}

// SPDX-License-Identifier: Apache-2.0
// Manual K05 test adapter. The consumer provides the entire unmodified translation unit.
#include <cstddef>
#include <type_traits>
#include <vector>

#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <api.h>
#include <cuda_emu.h>

namespace {
// Each launch registers the array it actually uses, including the emulator's 4096-byte guard.
alignas(128) thread_local uint8_t sm[49152 + 4096];
alignas(128) thread_local uint32_t smem[8968 + 1024], cnt_s[1024 + 1024];
struct RouterP;
template <class F, class... Rest>
void dispatch(SpkRt*, F, dim3, dim3, size_t, RouterP, Rest...);

struct Trace {
  uint32_t one, three, eight, batch, select, fill, clear;
};
thread_local Trace trace;
thread_local uint32_t* tail;
thread_local size_t tail_bytes;

// Only the single synchronous host equivalent of k05_router.cu:556 is accepted.
void cudaMemsetAsync(void* dst, int value, size_t n, cudaStream_t stream) {
  if (!tail || dst != tail || n != tail_bytes || value || stream || trace.clear++)
    emu::stop("K05 unexpected tail clear");
  memset(dst, 0, n);
}
}  // namespace

#undef SPK_CUDA
#define SPK_CUDA(rt, call) call
#undef spk_launch
#define spk_launch dispatch
#include "k05_router.cu"
#undef spk_launch
#undef SPK_CUDA

static_assert(SPK_L2HINT_K05 == 0, "use the consumer's no-hint build mode");
static_assert(sizeof(SpkStepCtl) == 512 && offsetof(SpkStepCtl, active_routes) == 376 &&
              offsetof(SpkStepCtl, commit_row) == 328);
static_assert(sizeof(Trace) == 28);

// K03 is outside this standalone executable. Never return success for that fallback.
SpkStatus spk_linear_launch(SpkRt*, const SpkLinearArgs*, const char*, bool, bool) {
  return SPK_E_UNSUPPORTED;
}

namespace {
template <class F, class... Rest>
void dispatch(SpkRt* rt, F kernel, dim3 grid, dim3 block, size_t bytes, RouterP p, Rest... rest) {
  if constexpr (std::is_same_v<F, decltype(&k_router_select)>) {
    if (kernel != k_router_select) emu::stop("K05 unexpected selector");
    ++trace.select;
    emu::shared_region(smem, sizeof smem);
    emu::weights(p.bias, p.e * sizeof(float));
  } else if constexpr (std::is_same_v<F, decltype(&k_router_fill)>) {
    if (kernel == k_router_fill) {
      ++trace.fill;
      emu::shared_region(cnt_s, sizeof cnt_s);
      emu::weights(nullptr, 0);
    } else if (kernel == k_router_gate_rows) {
      ++trace.batch;
      emu::shared_region(sm, sizeof sm);
      emu::weights(p.gate, size_t(p.e) * p.d * 2);
    } else {
      emu::stop("K05 unexpected rows kernel");
    }
  } else {
    if (p.wide) emu::stop("K05 wide decode requires ld.global.u32");
    if (kernel == k_router_gate<1, 12>) ++trace.one;
    else if (kernel == k_router_gate<3, 12>) ++trace.three;
    else if (kernel == k_router_gate<8, 6>) ++trace.eight;
    else emu::stop("K05 unexpected gate");
    emu::shared_region(sm, sizeof sm);
    emu::weights(p.gate, size_t(p.e) * p.d * 2);
  }
  emu::launch(rt, kernel, grid, block, bytes, p, rest...);
  emu::weights(nullptr, 0);
}

constexpr unsigned E = 37, K = 4;
struct Shape {
  unsigned rows, d, entry, commit, prune;
};
constexpr Shape cases[] = {
    {4, 35, 0, 2, 1}, {3, 35, 0, 0, 0}, {8, 35, 2, 0, 1},
    {11, 35, 0, 0, 1}, {33, 264, 3, 0, 1}, {33, 264, 11, 0, 1}, {1, 16, 0, 0, 0}};

template <class T>
void read_array(std::vector<T>& v) {
  if (fread(v.data(), sizeof(T), v.size(), stdin) != v.size()) emu::stop("K05 short input");
}
template <class T>
void send(const std::vector<T>& v) {
  if (fwrite(v.data(), sizeof(T), v.size(), stdout) != v.size()) emu::stop("K05 short output");
}
template <class T>
std::vector<T> guarded(size_t n) {
  static_assert(sizeof(T) == 4);
  std::vector<T> v(n + 64);
  memset(v.data(), 0xa5, v.size() * sizeof(T));
  return v;
}

int run(Shape q, unsigned seed) {
  const unsigned routes = q.rows * K, slots = E * 32 + routes;
  const unsigned limit = E + (routes + 15) / 16;
  // Pad the last four-warp gate block. Its inactive warps form a row pointer.
  std::vector<uint16_t> gate(40 * q.d), x(q.rows * q.d);
  std::vector<float> bias(E);
  read_array(gate);
  read_array(x);
  read_array(bias);
  if (fgetc(stdin) != EOF || ferror(stdin)) emu::stop("K05 input length");
  if ((uintptr_t(gate.data()) | uintptr_t(x.data())) & 15u) emu::stop("K05 unaligned input");

  auto logits = guarded<float>(q.rows * E);
  auto ids = guarded<int32_t>(routes);
  auto weights = guarded<float>(routes);
  auto groups = guarded<uint32_t>(1 + 2 * limit + 3 * slots);
  std::vector<SpkStepCtl> control(13);
  memset(control.data(), 0xa5, control.size() * sizeof(SpkStepCtl));
  for (unsigned i = 0; i < 11; ++i) {
    control[1 + i].commit_row = q.commit;
    control[1 + i].active_routes = 7 + i;
  }

  SpkRouterArgs a{};
  a.gate.format = SPK_FMT_RAW_BF16;
  a.gate.dev = gate.data();
  a.gate.n = E;
  a.gate.k = q.d;
  a.gate.bytes = E * q.d * 2;
  a.x = x.data();
  a.bias = bias.data();
  a.logits = logits.data() + 32;
  a.ids = ids.data() + 32;
  a.weights = weights.data() + 32;
  a.groups = groups.data() + 32;
  a.ctl = control.data() + 1;
  a.rows = q.rows;
  a.row_sel = q.commit ? SPK_ROWS_COMMIT : SPK_ROWS_ALL;
  a.entry_rows = q.entry;
  a.top_k = K;
  a.routed_scale = 2;
  a.prune = q.prune;
  a.min_k = 1;
  a.cum_mass = 0.5f;

  tail = groups.data() + 32 + 1 + 2 * limit + 2 * slots + routes;
  tail_bytes = E * 4;
  trace = {};
  emu::B.rng = seed;
  SpkRt rt{};
  if (spk_k_router_topk(&rt, &a) != SPK_OK || rt.err[0]) {
    fprintf(stderr, "K05 launch failed: %s\n", rt.err);
    return 1;
  }
  tail = nullptr;
  if (fwrite(&trace, sizeof trace, 1, stdout) != 1) return 1;
  send(logits);
  send(ids);
  send(weights);
  send(groups);
  send(control);
  send(gate);
  send(x);
  send(bias);
  return fflush(stdout) == 0 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 3 || strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '6') return 2;
  return run(cases[argv[1][0] - '0'], unsigned(strtoul(argv[2], nullptr, 10)));
}

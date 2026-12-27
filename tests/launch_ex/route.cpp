// The unchanged spk_launch_alone of Sparkplug's common.cuh over emu/launch_ex.h. Built and driven by check.py, once with
// a recorder between the two and once without.
#ifdef RECORD
#define cudaLaunchKernelEx recorded_launch  // the name common.cuh calls
#endif
#include "cuda_emu.h"  // adapters/sparkplug
#undef cudaLaunchKernelEx
#include "launch_ex.h"

static cudaLaunchConfig_t last;
static cudaLaunchAttribute last_attrs[2];
static int launches = 0;

template <class... K, class... A>
int recorded_launch(const cudaLaunchConfig_t* config, void (*kernel)(K...), A&&... args) {
  last = *config;
  launches++;
  for (unsigned i = 0; i < config->numAttrs && i < 2; i++) last_attrs[i] = config->attrs[i];
  return cudaLaunchKernelEx(config, kernel, std::forward<A>(args)...);
}

namespace {
constexpr uint32_t kX = 3, kY = 2, kThreads = 64, kSmem = 256;
alignas(128) uint8_t region[kSmem + 4096];
char main_stream, side_stream;

struct Step {
  uint32_t* out;
  uint32_t scale;
};

__global__ void k_step(Step p, uint32_t add) {
  uint32_t* const sm = reinterpret_cast<uint32_t*>(region);
  sm[threadIdx.x] = threadIdx.x * p.scale;
  __syncthreads();
  p.out[(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] += sm[blockDim.x - 1u - threadIdx.x] + blockIdx.y * 1000u + blockIdx.x + add;
}

bool ran(const uint32_t* out) {
  bool ok = true;
  for (uint32_t i = 0; i < kX * kY * kThreads; i++) {
    const uint32_t t = i % kThreads, b = i / kThreads;
    ok &= out[i] == (kThreads - 1u - t) * 7u + b / kX * 1000u + b % kX + 5u;
  }
  return ok && out[kX * kY * kThreads] == 0u;
}

struct Case {
  const char* name;
  bool alone;
  int lane, pdl, prio;
  unsigned count;
  int ids[2], values[2];
};
constexpr int PDL = cudaLaunchAttributeProgrammaticStreamSerialization, PRIO = cudaLaunchAttributePriority;
const Case cases[] = {
    {"alone, main lane", true, 0, 1, -3, 0, {}, {}},
    {"alone, side lane", true, 1, 1, -3, 1, {PRIO}, {-3}},
    {"alone, side lane without a priority", true, 1, 1, 0, 0, {}, {}},
    {"dependent, main lane", false, 0, 1, -3, 1, {PDL}, {1}},
    {"dependent, side lane", false, 1, 1, -3, 2, {PDL, PRIO}, {1, -3}},
    {"dependent, switched off", false, 0, 0, -3, 0, {}, {}},
};
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  SpkRt* rt = emu::runtime(20);
  rt->stream = reinterpret_cast<cudaStream_t>(&main_stream);
  rt->side = reinterpret_cast<cudaStream_t>(&side_stream);
  bool all = true;
  for (const Case& c : cases) {
    uint32_t out[kX * kY * kThreads + 1] = {};
    rt->lane = c.lane, rt->pdl = c.pdl, rt->side_prio = c.prio;
    launches = 0;
    const dim3 grid(kX, kY);
    const Step p = {out, 7};
    if (c.alone) spk_launch_alone(rt, k_step, grid, kThreads, kSmem, p, 5);
    else spk_launch_as(rt, true, k_step, grid, kThreads, kSmem, p, 5);
    bool ok = ran(out);
#ifdef RECORD
    // By member order, as in launch_ex.h: gridDim and blockDim are macros here.
    const auto& [g, b, smem, stream, attrs, count] = last;
    (void)attrs;
    ok &= launches == 1 && g.x == kX && g.y == kY && g.z == 1 && b.x == kThreads && b.y == 1 && b.z == 1 && smem == kSmem;
    ok &= stream == (c.lane ? rt->side : rt->stream) && count == c.count;
    for (unsigned i = 0; i < c.count; i++) {
      ok &= last_attrs[i].id == c.ids[i];
      ok &= (c.ids[i] == PDL ? last_attrs[i].val.programmaticStreamSerializationAllowed : last_attrs[i].val.priority) == c.values[i];
    }
#endif
    printf("%s: %s\n", c.name, ok ? "ok" : "WRONG");
    all &= ok;
  }
  return all ? 0 : 1;
}

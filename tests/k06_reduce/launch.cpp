// The slot reduction of the unchanged k06_experts.cu on the CPU emulator, through spk_expert_reduce_launch. Built, fed and
// judged by check.py: this file holds no expected output.
//
//   launch CASE OUTPUT   three runs of the case. OUTPUT gets y and out as each run leaves them
//   launch refusals      calls of the public entries that must not get as far as a launch
//   launch empty | wide  launches that must stop the process
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <sys/mman.h>
#include <unistd.h>

#include <string>

// The emulator's cudaLaunchKernelEx under another name. common.cuh's own spk_launch gets the one below, which keeps what
// it was given and passes it on.
#undef spk_launch
#define cudaLaunchKernelEx emulated_launch
#include "launch_ex.h"
#undef cudaLaunchKernelEx

namespace {
struct Launch {
  const void* kernel;
  dim3 grid, block;
  size_t smem;
  cudaStream_t stream;
  int pdl, priority;  // -1: without the attribute
};
std::vector<Launch> launches;
alignas(128) thread_local float sum_s[8192 + 64 + 1024]; // the kernel's `extern __shared__` array, and the emulator's guard
alignas(128) thread_local uint32_t smem[32768];          // the other kernels', which never run here
}  // namespace

template <class... K, class... A>
int cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(K...), A&&... args) {
  const auto& [grid, block, bytes, stream, attrs, count] = *config;
  Launch l = {(const void*)kernel, grid, block, bytes, stream, -1, -1};
  for (unsigned i = 0; i < count; i++)
    (attrs[i].id == cudaLaunchAttributePriority ? l.priority : l.pdl) =
        attrs[i].id == cudaLaunchAttributePriority ? attrs[i].val.priority : attrs[i].val.programmaticStreamSerializationAllowed;
  launches.push_back(l);
  return emulated_launch(config, kernel, std::forward<A>(args)...);
}

// What the rest of the file needs to compile and link. None of it is part of the reduction, and none of it returns.
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset"); }
#include K06_SOURCE
bool spk_expert_batch_takes(const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_expert_ring(SpkRt*, const SpkExpertArgs*, void*) { emu::stop("k07_ring.cu"); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { emu::stop("k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
SpkStatus spk_mxfp4_prefill(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
bool spk_s2_takes(const SpkExpertArgs*) { return false; }  // asked before any argument is checked
SpkStatus spk_s2_experts(SpkRt*, const SpkExpertArgs*, uint32_t) { emu::stop("k08_s2.cu"); }

namespace {
struct Header {
  uint32_t rows, top_k, k, flags;
  float eps;
};

// Memory between two pages that cannot be touched, against the one behind it or the one in front.
struct Pages {
  size_t bytes, room;
  uint8_t fill, *first, *data;
  Pages(size_t bytes, bool end, uint8_t fill) : bytes(bytes), fill(fill) {
    const size_t page = sysconf(_SC_PAGESIZE);
    room = (bytes + page - 1) / page * page;
    uint8_t* all = (uint8_t*)mmap(nullptr, room + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (all == MAP_FAILED || mprotect(all + page, room, PROT_READ | PROT_WRITE)) emu::stop("no memory");
    first = all + page, data = end ? first + room - bytes : first;
    memset(first, fill, room);
  }
  bool intact() const {  // the part of the pages that is not the array's
    for (const uint8_t* p = first; p < first + room; p++)
      if ((p < data || p >= data + bytes) && *p != fill) return false;
    return true;
  }
};

int cases(const char* from, const char* to) {
  Header h;
  FILE *in = fopen(from, "rb"), *out = fopen(to, "wb");
  if (!in || !out || fread(&h, sizeof h, 1, in) != 1) return 2;
  std::vector<uint8_t> y((size_t)h.rows * h.top_k * h.k * 4), weight((size_t)h.k * 2);
  if (fread(y.data(), 1, y.size(), in) != y.size() || fread(weight.data(), 1, weight.size(), in) != weight.size() || fgetc(in) != EOF) return 2;
  fclose(in);

  int bad = 0;
  for (int run = 0; run < 3; run++) {
    const bool end = run != 1, skip = h.flags & 1;
    const uint8_t fill = run == 1 ? 0xEE : 0x55;
    Pages ys(y.size(), end, fill), outs((size_t)h.rows * h.k * 2, end, fill), weights(weight.size(), end, fill);
    memcpy(ys.data, y.data(), y.size());
    memcpy(weights.data, weight.data(), weight.size());
    if (mprotect(weights.first, weights.room, PROT_READ)) return 2;

    SpkRt* rt = emu::runtime(3);
    rt->stream = (cudaStream_t)16, rt->side = (cudaStream_t)32;
    rt->lane = run == 1, rt->side_prio = -5, rt->pdl = run != 2;
    SpkExpertArgs a = {};  // the reduction needs nothing else of a call
    a.y = ys.data, a.rows = h.rows, a.top_k = h.top_k, a.flags = h.flags, a.eps = h.eps;
    if (!skip || run == 1) a.out = outs.data, a.latent_norm_weight = weights.data;  // may be null when they are not used
    emu::B.rng = run + 1;
    launches.clear();
    const SpkStatus status = spk_expert_reduce_launch(rt, &a, h.k);

    fwrite(ys.data, 1, ys.bytes, out), fwrite(outs.data, 1, outs.bytes, out);
    const Launch l = launches.empty() ? Launch{} : launches[0];
    const bool dispatched = status == SPK_OK && launches.size() == 1 && l.kernel == (const void*)k_expert_reduce && l.grid.x == h.rows && l.grid.y == 1 &&
                            l.grid.z == 1 && l.block.x == 256 && l.block.y == 1 && l.block.z == 1 && l.smem == 4 * ((size_t)h.k + 8) &&
                            l.stream == (rt->lane ? rt->side : rt->stream) && l.pdl == (rt->pdl ? 1 : -1) && l.priority == (rt->lane ? -5 : -1);
    if (!dispatched) bad = 1, printf("run %d dispatch: status %d, %zu launches, grid %u, block %u, %zu bytes, pdl %d, priority %d\n", run, (int)status, launches.size(), l.grid.x, l.block.x, l.smem, l.pdl, l.priority);
    if (!ys.intact() || !outs.intact()) bad = 1, printf("run %d guard: a write next to y or out\n", run);
  }
  return fclose(out) ? 2 : bad;
}

// What keeps a call that the reduction could not take away from it: 32 slots a row, which are the bits of a word,
// 8,192 columns in shared memory, and pointers. All three entries end in the reduction.
int refusals() {
  struct Entry {
    const char* name;
    SpkStatus (*call)(SpkRt*, const SpkExpertArgs*);
    uint32_t format, group, code_bits, scale_bytes;
  };
  const Entry entries[] = {{"K06 w25_decode: ", spk_k_w25_decode, SPK_FMT_W25Q2, 64, 2, 2},
                           {"K07 w25_prefill: ", spk_k_w25_prefill, SPK_FMT_W25Q2, 64, 2, 2},
                           {"K08 mxfp4_moe: ", spk_k_mxfp4_moe, SPK_FMT_MXFP4, 32, 4, 1}};
  const std::string window = "null experts, input or groups, or an empty window", norm = "null output or norm weight";
  int count = 0, failed = 0;
  for (const Entry& e : entries) {
    alignas(128) static uint8_t memory[4][4096];
    auto refuse = [&](SpkStatus status, const std::string& why, uint32_t k, auto change) {
      SpkExpertArgs a = {};
      a.experts.dev = memory[0], a.experts.format = e.format, a.experts.n = 64, a.experts.k = k;
      a.experts.bytes = a.experts.stride_bytes = 2 * (64ull * k * e.code_bits / 8 + 64ull * k / e.group * e.scale_bytes);
      a.a = a.groups = memory[0], a.latent_norm_weight = memory[0];
      a.h = memory[1], a.y = memory[2], a.out = memory[3], a.rows = 1, a.top_k = 32;
      change(a);
      memset(memory, 0x55, sizeof memory);
      launches.clear();
      SpkRt* rt = emu::runtime(3);
      const SpkStatus got = e.call(rt, &a);
      bool same = true;
      for (auto& part : memory)
        for (uint8_t b : part) same &= b == 0x55;
      count++;
      if (got == status && rt->err == e.name + why && same && launches.empty()) return;
      failed++, printf("refusal \"%s%s\": status %d, \"%s\", %zu launches\n", e.name, why.c_str(), (int)got, rt->err, launches.size());
    };
    using A = SpkExpertArgs&;
    refuse(SPK_E_INVALID, window, 64, [](A a) { a.top_k = 33; });
    refuse(SPK_E_INVALID, window, 64, [](A a) { a.top_k = 0; });
    refuse(SPK_E_INVALID, window, 64, [](A a) { a.rows = 0; });
    refuse(SPK_E_INVALID, "the CUDA expert kernels need the h and y scratch buffers", 64, [](A a) { a.y = nullptr; });
    refuse(SPK_E_UNSUPPORTED, "the input and h must be 4-byte aligned, y 8-byte aligned", 64, [](A a) { a.y = memory[2] + 4; });
    refuse(SPK_E_INVALID, norm, 64, [](A a) { a.out = nullptr; });  // and so 32 slots are not too many
    refuse(SPK_E_INVALID, norm, 64, [](A a) { a.latent_norm_weight = nullptr; });
    refuse(SPK_E_INVALID, "latent width 8256 exceeds the reduction's shared memory", 8256, [](A) {});
  }
  printf("refusals: %d of %d\n", count - failed, count);
  return failed != 0;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  emu::shared_region(sum_s, sizeof sum_s);
  if (mode == "refusals") return refusals();
  if (mode == "empty" || mode == "wide") {
    SpkExpertArgs a = {};
    a.rows = mode == "wide", a.top_k = 1, a.flags = 1;
    return spk_expert_reduce_launch(emu::runtime(3), &a, mode == "wide" ? 25344 : 64);  // 32 bytes past the 99 KiB of a block
  }
  return argc == 3 ? cases(argv[1], argv[2]) : 2;
}

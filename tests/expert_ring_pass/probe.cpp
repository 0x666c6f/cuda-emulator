// SPDX-License-Identifier: Apache-2.0
// One W25 prefill call of expert_ring.rs through the unchanged k06_experts.cu, over the files of expected.cpp in the current
// directory: `whole`, with a slot of h for every route (k_expert_gemm), or `ring` (k07_ring.cu). Built and judged by check.py.
//   probe whole|ring SEED SMS CLAMP
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <string>
#include <type_traits>
#include <vector>

static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
[[noreturn]] static void approximate() { emu::stop("a tanhf argument from 0.6 on: the device's approximate instructions"); }

// The device's tanhf, for the ring, in place of the C library's: the steps that common.cuh gives for clamp_tanh, at a clamp of
// one. Its caller takes the larger of the result and zero, so any negative value will do for a large negative argument.
extern "C" float tanhf(float u) noexcept {
  if (u >= 0x1.333334p-1f) approximate();
  if (u <= -0x1.333334p-1f) return -1.0f;
  const float z = u * u;
  float t = __fmaf_rn(z, 0x1.01e104p-6f, -0x1.ac795cp-5f);
  t = __fmaf_rn(t, z, 0x1.10b282p-3f);
  t = __fmaf_rn(t, z, -0x1.5553dap-2f);
  t = t * z;
  return __fmaf_rn(t, u, u);
}

namespace {
std::string launched;  // check.py renames spk_launched to traced_launch

// clamp_tanh of common.cuh, its text cut out by check.py. Its two approximate instructions give NaN, and no argument may
// come to the branch that uses them.
#undef asm
#define asm(...) e = q = __uint_as_float(0x7FC00000u)
#define clamp_tanh clamp_tanh_text
#include "clamp_tanh.inc"
#undef clamp_tanh
#undef asm
#define asm(...) emu::no_instruction()
float clamp_tanh_exact(float x, const ClampP& c) {
  if (x >= c.from) approximate();
  return clamp_tanh_text(x, c);
}
#define clamp_tanh clamp_tanh_exact

// Whole copies or zeros: the widths here are multiples of a window.
void copy_or_zero(void* dst, const void* src, uint32_t bytes, uint32_t size) {
  static const uint32_t zero[4] = {};
  if (bytes != 0 && bytes != size) emu::stop("a cp.async with part of its bytes");
  emu::copy_async(dst, bytes ? src : zero, size);
}
#define cp_async4z(dst, src, n) copy_or_zero((dst), (src), (n), 4)
#define cp_async16z(dst, src, n) copy_or_zero((dst), (src), (n), 16)

// The file's two asm statements, in mma_f16_new and mma_f16_acc. Any other text stops where it runs.
void tensor(const char* text, float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  static const std::string head = R"("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, )";
  static const std::string in = R"("r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))";
  auto out = [](const std::string& m) { return " : \"" + m + "f\"(c[0]), \"" + m + "f\"(c[1]), \"" + m + "f\"(c[2]), \"" + m + "f\"(c[3]) : "; };
  if (text == head + R"({%10,%10,%10,%10};\n")" + out("=") + in + R"(, "f"(zero))")
    c[0] = c[1] = c[2] = c[3] = 0.0f;
  else if (text != head + R"({%0,%1,%2,%3};\n")" + out("+") + in)
    emu::no_instruction();
  const uint32_t b[2] = {b0, b1};
  emu::mma_fp16(c, a, b);
}

// The kernels' `extern __shared__` arrays.
alignas(128) thread_local uint32_t smem[98304 / 4];
alignas(128) thread_local float sum_s[2048];
struct ExpP;
struct RedP;

int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset of k06_experts.cu"); }

#undef spk_launch
template <class... K, class... A>
void experts_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (std::is_same_v<void(K...), void(RedP)>)
    emu::shared_region(sum_s, sizeof sum_s);
  else if (std::is_same_v<void(K...), void(ExpP, ClampP)>)
    emu::shared_region(smem, sizeof smem);
  else
    emu::stop("a kernel of k06_experts.cu other than the GEMM and the reduction");
  emu::launch(rt, kernel, grid, block, bytes, args...);
}
}  // namespace
#define spk_launch experts_launch
#define spk_launch_alone experts_launch
#ifndef RAW_PTX
#undef volatile
#define volatile(...) ("" : : "r"((tensor(#__VA_ARGS__, c, a, b0, b1), 0)))
#endif
#include "k06_experts.cu"

SpkStatus traced_launch(SpkRt*, const char* what) {
  launched += (launched.empty() ? "" : ", ") + std::string(what);
  return SPK_OK;
}

// Files that neither call reaches.
bool spk_expert_batch_takes(const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { emu::stop("k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
SpkStatus spk_mxfp4_prefill(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
bool spk_s2_takes(const SpkExpertArgs*) { emu::stop("k08_s2.cu"); }
SpkStatus spk_s2_experts(SpkRt*, const SpkExpertArgs*, uint32_t) { emu::stop("k08_s2.cu"); }

namespace {
constexpr uint32_t kMid = 4096, kLat = 768, kTopK = 10, kRows = 256, kRecord = 1769472, kGuard = 4096;

std::vector<uint8_t> read(const std::string& name) {
  FILE* f = fopen(name.c_str(), "rb");
  if (!f || fseek(f, 0, SEEK_END)) exit(3);
  std::vector<uint8_t> v(ftell(f));
  rewind(f);
  if (fread(v.data(), 1, v.size(), f) != v.size()) exit(3);
  fclose(f);
  return v;
}

// Bytes on a line boundary between two guards: an input, which must keep them, or an output, which must come to have them.
struct Buffer {
  const char* name;
  std::vector<uint8_t> want, store;
  uint8_t* data;
  Buffer(const char* name, std::vector<uint8_t> bytes, bool output)
       : name(name), want(std::move(bytes)), store(want.size() + 2 * kGuard + 128, 0x5A) {
    data = (uint8_t*)(((uintptr_t)store.data() + kGuard + 127) & ~(uintptr_t)127);
    if (output)
      memset(data, 0xC5, want.size());
    else
      memcpy(data, want.data(), want.size());
  }
  uint32_t differ(size_t row) const {
    uint32_t n = 0;
    for (size_t i = 0; i < want.size(); i += row) n += memcmp(data + i, want.data() + i, row) != 0;
    return n;
  }
  bool guarded() const {
    for (const uint8_t& at : store)
      if ((&at < data || &at >= data + want.size()) && at != 0x5A) return false;
    return true;
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const std::string side = argv[1];
  if (side != "whole" && side != "ring") return 2;
  Buffer experts("experts", read("experts"), false), a("a", read("a"), false);
   Buffer norm("norm", read("norm"), false), groups("groups", read("groups"), false);
  Buffer state("state", std::vector<uint8_t>(4 * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES), false);
  Buffer h("h", read("h_" + side), true), y("y", read("y"), true), out("out", read("out"), true);

  SpkExpertArgs args = {};
  args.experts.dev = experts.data, args.experts.bytes = experts.want.size(), args.experts.format = SPK_FMT_W25Q2;
  args.experts.n = kMid, args.experts.k = kLat, args.experts.stride_bytes = kRecord, args.experts.aux = 0x8777788878887888ull;
  args.a = a.data, args.groups = groups.data, args.h = h.data, args.y = y.data, args.out = out.data;
  args.latent_norm_weight = norm.data, args.eps = 1e-5f, args.clamp = (float)atof(argv[4]), args.rows = kRows, args.top_k = kTopK;
  args.chunk_rows = side == "ring" ? (spk_expert_ring_slots() + kTopK - 1) / kTopK : kRows;
  const uint32_t slots = args.chunk_rows * kTopK;
  if (h.want.size() != (size_t)slots * kMid * 2 || y.want.size() != kRows * kTopK * kLat * 4 || out.want.size() != kRows * kLat * 2) return 3;

  SpkRt* rt = emu::runtime(atoi(argv[3]));
  free(rt->expert_next);
  rt->expert_next = state.data;
  emu::B.rng = atoi(argv[2]);
  emu::weights(experts.data, experts.want.size());
  const SpkStatus status = spk_k_w25_prefill(rt, &args);

  std::string outside;
  for (const Buffer* b : {&experts, &a, &norm, &groups, &state, &h, &y, &out}) {
    const bool input = b != &h && b != &y && b != &out;
    if (input && b->differ(b->want.size())) outside += std::string(" ") + b->name;
    if (!b->guarded()) outside += std::string(" ") + b->name + " guard";
  }
  printf("%s: %d%s | %s | differ: h %u of %u, y %u of %u, out %u of %u | outside:%s\n", side.c_str(), (int)status, rt->err, launched.c_str(),
         h.differ(kMid * 2), slots, y.differ(kLat * 4), kRows * kTopK, out.differ(kLat * 2), kRows, outside.empty() ? " nothing" : outside.c_str());
}

// Calls the linked, unchanged K03 slice through its exported launchers. Synthetic weights and activations.
#include "cuda_emu.h" // adapters/sparkplug

#include <vector>

void linear_region();
void batch_region();
void fp8_region();
bool spk_linear_batch_takes(const SpkLinearArgs*);
bool spk_linear_fp8_takes(const SpkLinearArgs*);

namespace {
uint32_t draw() {
  static uint32_t s = 0x9E3779B9u;
  s ^= s << 13, s ^= s >> 17, s ^= s << 5;
  return s;
}

struct Call {
  std::vector<uint64_t> weight, x, y;
  SpkLinearArgs a = {};
  // Every byte of a tile is a finite E4M3 code or a scale near 1, or any INT4 code and a small BF16 scale.
  Call(uint32_t format, uint32_t n, uint32_t k, uint32_t rows) : x(rows * k / 4u), y(rows * n / 2u) {
    const bool int4 = format == SPK_FMT_INT4G32_T16;
    const uint32_t groups = k / 32u, codes = groups * (int4 ? 256u : 512u), stride = groups * (int4 ? 296u : 528u);
    weight.resize(n / 16u * (size_t)stride / 8u);
    uint8_t* w = (uint8_t*)weight.data();
    for (size_t i = 0; i < weight.size() * 8u; i++) {
      const uint32_t at = i % stride, r = draw() >> 8;
      if (int4) w[i] = at < codes || at >= groups * 288u ? r : at % 2u ? 0x3C : r & 0x7Fu;
      else w[i] = at < codes ? (r & 0x80u) | (r % 0x60u) : 124u + r % 7u;
    }
    for (size_t i = 0; i < x.size() * 4u; i++) ((uint16_t*)x.data())[i] = f32_to_bf16(((int)(draw() >> 16) - 32768) * 0x1p-14f);
    a.w.dev = weight.data(), a.w.bytes = weight.size() * 8u, a.w.format = format, a.w.n = n, a.w.k = k, a.w.stride_bytes = stride;
    a.x = x.data(), a.y = y.data(), a.rows = rows, a.epilogue = SPK_EPI_NONE, a.row_sel = SPK_ROWS_ALL;
    emu::weights(a.w.dev, a.w.bytes);
  }
};

int fail(SpkRt* rt, const char* what) {
  fprintf(stderr, "%s: %s\n", what, rt->err);
  return 1;
}

// k03_batch.cu: "Every row comes out bit for bit as it does alone (k03_linear.cu)".
int batch(SpkRt* rt, uint32_t format, uint32_t k) {
  constexpr uint32_t kN = 128, kRows = 9;
  Call c(format, kN, k, kRows);
  c.a.epilogue = SPK_EPI_F32; // the sums themselves, before a rounding to BF16 can hide a difference
  std::vector<uint8_t> parts(SPK_LINEAR_PARTS_BYTES);
  rt->linear_parts[0] = parts.data();
  rt->forked = 1; // the last grid then goes through cudaLaunchKernelEx
  if (!spk_linear_batch_takes(&c.a)) return fail(rt, "the batch kernels do not take the call");
  batch_region();
  if (spk_k_linear_decode(rt, &c.a) != SPK_OK) return fail(rt, "batch");
  const std::vector<uint64_t> together = c.y;
  linear_region();
  uint32_t different = 0, odd = 0;
  for (uint32_t r = 0; r < kRows; r++) {
    SpkLinearArgs one = c.a;
    one.rows = 1, one.x = (const uint16_t*)c.x.data() + (size_t)r * k, one.y = (uint32_t*)c.y.data() + (size_t)r * kN;
    if (spk_k_linear_decode(rt, &one) != SPK_OK) return fail(rt, "one row");
  }
  const uint32_t *both = (const uint32_t*)together.data(), *alone = (const uint32_t*)c.y.data();
  for (uint32_t i = 0; i < kRows * kN; i++) {
    different += both[i] != alone[i];
    odd += (alone[i] & 0x7F800000u) == 0x7F800000u || (alone[i] & 0x7FFFFFFFu) == 0u || (i >= kN && alone[i] == alone[i - kN]);
  }
  printf("%u values, %u different, %u zero, not finite or as in the row before\n", kRows * kN, different, odd);
  return different != 0u || odd != 0u;
}
}  // namespace

int main(int argc, char** argv) {
  const char* mode = argc == 2 ? argv[1] : "";
  SpkRt* rt = emu::runtime(48);
  if (!strcmp(mode, "batch_mxfp8")) return batch(rt, SPK_FMT_MXFP8_T16, 256);
  if (!strcmp(mode, "batch_int4")) return batch(rt, SPK_FMT_INT4G32_T16, 256);
  if (!strcmp(mode, "batch_u4")) return batch(rt, SPK_FMT_INT4G32_T16, 512);
  if (!strcmp(mode, "fp8")) {
    Call c(SPK_FMT_MXFP8_T16, SPK_FP8_MIN_N, 64, 1);
    std::vector<uint64_t> q(1024);
    rt->fp8_q = q.data(), rt->fp8_bytes = q.size() * 8u;
    c.a.reserved = SPK_LINEAR_FP8;
    if (!spk_linear_fp8_takes(&c.a)) return fail(rt, "the FP8 kernels do not take the call");
    fp8_region();
    if (spk_k_linear_prefill(rt, &c.a) != SPK_OK) return fail(rt, "fp8");
    fprintf(stderr, "went on\n");
  }
  return 2;
}

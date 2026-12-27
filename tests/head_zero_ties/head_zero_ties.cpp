/* head_zero_ties.cpp — standalone CPU emulator harness for Sparkplug's K13 Q2 head screen +
 * exact INT4-g32 rescore (`crates/sparkplug-cuda/kernels/k13_screen.cu` + `head_rescore.cuh`),
 * targeting the zero-activation row tie/overflow subset of
 * `head_screen::ties_flat_rows_and_wide_margins_take_the_exact_order` plus a non-overflowing
 * flag-clear / untouched-tail control and malformed-argument refusals.
 *
 *   head_zero_ties INPUTS_BIN OUTPUT_BIN GUARD FILL
 *
 * Built and driven by `head_zero_ties.py`. Does not modify the emulator core, adapter, or CMake.
 *
 * Modeled operations local to this fixture (absent from standalone emulator API 1 at c4049977):
 *   - short2 / make_short2 / make_uint4: POD vector helpers missing from emu/include/cuda_runtime.h.
 *   - __fsub_rn(a, b): emu::add_rn(a, -b) via IEEE sign-bit flip; does not modify emu/.
 *   - atomicAdd / atomicOr / atomicAnd (uint32_t*): cooperative single-host-thread RMW helpers
 *     (fibers yield only at barriers and warp ops; no cross-SM hardware memory-order model).
 *   - __shfl_sync(0xFFFFFFFFu, v, src_lane): indexed warp shuffle over internal emu::warp_op /
 *     emu::Lane (enforces full mask, whole-warp convergence, and src_lane < 32).
 *   - SPK_L2HINT_K13 = 0: disables inline PTX L2 hints in spk_l2hint.cuh so all weight loads route
 *     through __ldg against the contiguous read-only [head | q2_codes | q2_params] weight arena.
 *   - rt->screen_scratch allocation: adapters/sparkplug/runtime.cpp leaves screen_scratch NULL;
 *     allocated here with pre/post guard canaries filled with FILL.
 *   - Ephemeral compile-time lowering (in head_zero_ties.py): the two <<<...>>> chevron launches in
 *     head_rescore.cuh are lowered to spk_launch(...) in a temp copy after SHA-256 verification. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "api.h"

#define SPK_L2HINT_K13 0
#include <cuda_emu.h> /* Sparkplug adapter: ptx_traps.h, common.cuh, cuda_builtins.h */

/* ---- Fixture-local modeled operations ------------------------------------------------------- */

struct short2 {
  int16_t x, y;
};
static inline short2 make_short2(int16_t x, int16_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline float __fsub_rn(float a, float b) {
  return emu::add_rn(a, __uint_as_float(__float_as_uint(b) ^ 0x80000000u));
}

static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
  const uint32_t old = *addr;
  *addr = old + val;
  return old;
}

static inline uint32_t atomicOr(uint32_t* addr, uint32_t val) {
  const uint32_t old = *addr;
  *addr = old | val;
  return old;
}

static inline uint32_t atomicAnd(uint32_t* addr, uint32_t val) {
  const uint32_t old = *addr;
  *addr = old & val;
  return old;
}

namespace {

void shfl_idx_warp(emu::Lane* const l[32]) {
  for (uint32_t i = 0; i < 32u; i++) {
    const uint32_t src = l[i]->in[1];
    if (src > 31u) emu::stop("a shuffle reads past the warp");
    l[i]->out[0] = l[src]->in[0];
  }
}

}  // namespace

template <class T>
static inline T __shfl_sync(uint32_t mask, T v, uint32_t src_lane) {
  static_assert(sizeof(T) == 4, "32-bit shuffles");
  if (mask != 0xFFFFFFFFu) emu::stop("a shuffle over part of a warp");
  uint32_t in[2];
  memcpy(in, &v, 4);
  in[1] = src_lane;
  T r;
  memcpy(&r, emu::warp_op(shfl_idx_warp, in, 2).out, 4);
  return r;
}

/* Backing storage for k13_screen.cu's `extern __shared__ float xs[]` inside its unnamed namespace. */
namespace {
constexpr size_t kSharedRegionBytes = 128u << 10;
alignas(128) thread_local float xs[kSharedRegionBytes / sizeof(float)];
}  // namespace

#include K13_SCREEN_SOURCE

namespace {

int fail(const std::string& what) {
  fprintf(stderr, "head_zero_ties: %s\n", what.c_str());
  return 3;
}

struct AlignedBuf {
  std::vector<uint4> words;
  size_t byte_len = 0;

  explicit AlignedBuf(size_t bytes = 0, uint8_t fill = 0u) { reset(bytes, fill); }

  void reset(size_t bytes, uint8_t fill) {
    byte_len = bytes;
    words.assign((bytes + 15u) / 16u, make_uint4(0u, 0u, 0u, 0u));
    if (byte_len > 0u) memset(words.data(), (int)fill, byte_len);
  }

  uint8_t* data() { return (uint8_t*)words.data(); }
  const uint8_t* data() const { return (const uint8_t*)words.data(); }
};

struct CaseHeader {
  uint32_t v;
  uint32_t d;
  uint32_t rows;
  uint32_t cap;
  uint32_t min_rank;
  uint32_t margin_bits;
  uint32_t head_bytes;
  uint32_t codes_bytes;
  uint32_t params_bytes;
  uint32_t x_bytes;
  uint32_t ctl_bytes;
};

static_assert(sizeof(CaseHeader) == 44, "CaseHeader packed LE size");

bool read_bytes(const std::string& src, size_t& pos, void* dst, size_t n) {
  if (pos + n > src.size()) return false;
  if (n > 0u) memcpy(dst, src.data() + pos, n);
  pos += n;
  return true;
}

bool read_u32(const std::string& src, size_t& pos, uint32_t& out) {
  return read_bytes(src, pos, &out, sizeof out);
}

bool parse_u32_arg(const char* s, uint32_t& out) {
  if (!s || !s[0]) return false;
  char* end = nullptr;
  const unsigned long v = strtoul(s, &end, 0);
  if (!end || *end != '\0' || v > 0xFFFFFFFFul) return false;
  out = (uint32_t)v;
  return true;
}

bool check_all_byte(const uint8_t* p, size_t n, uint8_t expected) {
  for (size_t i = 0; i < n; i++) {
    if (p[i] != expected) return false;
  }
  return true;
}

size_t round_up16(size_t n) { return (n + 15u) & ~(size_t)15u; }

SpkHeadArgs make_args(const CaseHeader& h, const uint8_t* head_ptr, const uint8_t* codes_ptr, const uint8_t* params_ptr,
                      const uint8_t* x_ptr, float* approx_ptr, uint32_t* cand_ids_ptr, float* cand_logits_ptr,
                      SpkStepCtl* ctl_ptr) {
  SpkHeadArgs a = {};
  a.head.dev = head_ptr;
  a.head.bytes = h.head_bytes;
  a.head.format = (uint32_t)SPK_FMT_INT4G32_T16;
  a.head.n = h.v;
  a.head.k = h.d;
  a.head.group = 32u;
  a.head.tile_rows = 16u;
  a.head.stride_bytes = spk_up((uint64_t)(h.d / 32u) * 296u, 128u);

  a.q2_codes.dev = codes_ptr;
  a.q2_codes.bytes = h.codes_bytes;
  a.q2_codes.format = (uint32_t)SPK_FMT_Q2G64_CODES;
  a.q2_codes.n = h.v;
  a.q2_codes.k = h.d;
  a.q2_codes.group = 64u;
  a.q2_codes.tile_rows = 16u;

  a.q2_params.dev = params_ptr;
  a.q2_params.bytes = h.params_bytes;
  a.q2_params.format = (uint32_t)SPK_FMT_Q2G64_PARAMS;
  a.q2_params.n = h.v;
  a.q2_params.k = h.d;
  a.q2_params.group = 64u;
  a.q2_params.tile_rows = 16u;

  a.x = x_ptr;
  a.approx = approx_ptr;
  a.cand_ids = cand_ids_ptr;
  a.cand_logits = cand_logits_ptr;
  a.ctl = ctl_ptr;
  a.margin = __uint_as_float(h.margin_bits);
  a.ops = (uint32_t)(SPK_HEAD_SCREEN | SPK_HEAD_RESCORE);
  a.rows = h.rows;
  a.cap = h.cap;
  a.min_rank = h.min_rank;
  a.row_sel = (uint32_t)SPK_ROWS_ALL;
  a.entry_rows = 0u;
  return a;
}

bool run_refusals(SpkRt* rt, const SpkHeadArgs& valid, AlignedBuf& approx_buf, AlignedBuf& cand_ids_buf,
                  AlignedBuf& cand_logits_buf, AlignedBuf& ctl_buf, AlignedBuf& scratch_buf, uint32_t guard,
                  uint8_t fill, const uint8_t* ctl_init, std::string& err_out) {
  struct RefusalCase {
    const char* name;
    SpkStatus want;
    SpkHeadArgs args;
  };
  std::vector<RefusalCase> tests;

  {
    SpkHeadArgs bad = valid;
    bad.ops = (uint32_t)SPK_HEAD_RESCORE;
    tests.push_back({"rescore_without_screen", (SpkStatus)SPK_E_UNSUPPORTED, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.cap = 0u;
    tests.push_back({"zero_cap", (SpkStatus)SPK_E_INVALID, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.cap = (uint32_t)SPK_M2_SCREEN_CAP + 1u;
    tests.push_back({"cap_over_limit", (SpkStatus)SPK_E_INVALID, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.margin = -1.0f;
    tests.push_back({"negative_margin", (SpkStatus)SPK_E_INVALID, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.margin = NAN;
    tests.push_back({"nan_margin", (SpkStatus)SPK_E_INVALID, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.approx = nullptr;
    tests.push_back({"null_approx", (SpkStatus)SPK_E_UNSUPPORTED, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.row_sel = (uint32_t)SPK_ROWS_COMMIT;
    tests.push_back({"row_sel_commit", (SpkStatus)SPK_E_INVALID, bad});
  }
  {
    SpkHeadArgs bad = valid;
    bad.q2_params.dev = (const uint8_t*)valid.q2_params.dev + 4u;
    tests.push_back({"misaligned_q2_params", (SpkStatus)SPK_E_UNSUPPORTED, bad});
  }

  for (const RefusalCase& tc : tests) {
    memset(approx_buf.data(), (int)fill, approx_buf.byte_len);
    memset(cand_ids_buf.data(), (int)fill, cand_ids_buf.byte_len);
    memset(cand_logits_buf.data(), (int)fill, cand_logits_buf.byte_len);
    memset(ctl_buf.data(), (int)fill, ctl_buf.byte_len);
    memcpy(ctl_buf.data() + guard, ctl_init, sizeof(SpkStepCtl));
    memset(scratch_buf.data(), (int)fill, scratch_buf.byte_len);
    rt->err[0] = '\0';

    const SpkStatus st = spk_head_q2_screen(rt, &tc.args);
    if (st != tc.want || rt->err[0] == '\0') {
      err_out = std::string("refusal ") + tc.name + ": expected status " + std::to_string(tc.want) +
                ", got " + std::to_string(st) + " (" + rt->err + ")";
      return false;
    }
    if (!check_all_byte(approx_buf.data(), approx_buf.byte_len, fill) ||
        !check_all_byte(cand_ids_buf.data(), cand_ids_buf.byte_len, fill) ||
        !check_all_byte(cand_logits_buf.data(), cand_logits_buf.byte_len, fill) ||
        !check_all_byte(scratch_buf.data(), scratch_buf.byte_len, fill) ||
        !check_all_byte(ctl_buf.data(), guard, fill) ||
        !check_all_byte(ctl_buf.data() + guard + sizeof(SpkStepCtl), guard, fill) ||
        memcmp(ctl_buf.data() + guard, ctl_init, sizeof(SpkStepCtl)) != 0) {
      err_out = std::string("refusal ") + tc.name + ": modified outputs or scratch";
      return false;
    }
  }
  rt->err[0] = '\0';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return fail("usage: head_zero_ties INPUTS_BIN OUTPUT_BIN GUARD FILL");

  uint32_t guard = 0u, fill_u32 = 0u;
  if (!parse_u32_arg(argv[3], guard) || guard == 0u || (guard & 15u) != 0u) return fail("invalid GUARD (must be positive multiple of 16)");
  if (!parse_u32_arg(argv[4], fill_u32) || fill_u32 > 255u) return fail("invalid FILL (0..255)");
  const uint8_t fill = (uint8_t)fill_u32;

  emu::require_build();
  emu::shared_region(xs, sizeof xs);

  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return fail("cannot open inputs");
  const std::string raw((std::istreambuf_iterator<char>(in)), {});
  size_t pos = 0u;

  char magic[4] = {};
  uint32_t version = 0u, n_cases = 0u;
  if (!read_bytes(raw, pos, magic, 4u) || memcmp(magic, "HZT1", 4u) != 0) return fail("bad input magic");
  if (!read_u32(raw, pos, version) || version != 1u) return fail("bad input version");
  if (!read_u32(raw, pos, n_cases) || n_cases == 0u) return fail("bad case count");

  SpkRt* rt = emu::runtime(1);
  AlignedBuf scratch_buf((size_t)2u * guard + (size_t)SPK_SCREEN_SCRATCH_BYTES, fill);
  rt->screen_scratch = scratch_buf.data() + guard;

  std::ofstream out(argv[2], std::ios::binary);
  if (!out) return fail("cannot open output");

  bool refusals_done = false;
  for (uint32_t c = 0u; c < n_cases; c++) {
    CaseHeader hdr = {};
    if (!read_bytes(raw, pos, &hdr, sizeof hdr)) return fail("truncated case header");
    if (hdr.ctl_bytes != sizeof(SpkStepCtl)) return fail("bad ctl_bytes");

    const size_t head_off = 0u;
    const size_t codes_off = round_up16(head_off + hdr.head_bytes);
    const size_t params_off = round_up16(codes_off + hdr.codes_bytes);
    const size_t arena_bytes = round_up16(params_off + hdr.params_bytes);

    AlignedBuf weight_arena(arena_bytes, 0u);
    AlignedBuf weight_copy(arena_bytes, 0u);
    AlignedBuf x_buf(hdr.x_bytes, 0u);
    AlignedBuf x_copy(hdr.x_bytes, 0u);
    std::vector<uint8_t> ctl_init(sizeof(SpkStepCtl));

    if (!read_bytes(raw, pos, weight_arena.data() + head_off, hdr.head_bytes) ||
        !read_bytes(raw, pos, weight_arena.data() + codes_off, hdr.codes_bytes) ||
        !read_bytes(raw, pos, weight_arena.data() + params_off, hdr.params_bytes) ||
        !read_bytes(raw, pos, x_buf.data(), hdr.x_bytes) ||
        !read_bytes(raw, pos, ctl_init.data(), sizeof(SpkStepCtl))) {
      return fail("truncated case payload");
    }
    memcpy(weight_copy.data(), weight_arena.data(), arena_bytes);
    memcpy(x_copy.data(), x_buf.data(), hdr.x_bytes);

    const size_t approx_bytes = (size_t)hdr.rows * (size_t)hdr.v * sizeof(float);
    const size_t ids_bytes = (size_t)hdr.rows * (size_t)hdr.cap * sizeof(uint32_t);
    const size_t logits_bytes = (size_t)hdr.rows * (size_t)hdr.cap * sizeof(float);

    AlignedBuf approx_buf((size_t)2u * guard + approx_bytes, fill);
    AlignedBuf cand_ids_buf((size_t)2u * guard + ids_bytes, fill);
    AlignedBuf cand_logits_buf((size_t)2u * guard + logits_bytes, fill);
    AlignedBuf ctl_buf((size_t)2u * guard + sizeof(SpkStepCtl), fill);

    const SpkHeadArgs args = make_args(
        hdr,
        weight_arena.data() + head_off,
        weight_arena.data() + codes_off,
        weight_arena.data() + params_off,
        x_buf.data(),
        (float*)(approx_buf.data() + guard),
        (uint32_t*)(cand_ids_buf.data() + guard),
        (float*)(cand_logits_buf.data() + guard),
        (SpkStepCtl*)(ctl_buf.data() + guard));

    emu::weights(weight_arena.data(), arena_bytes);

    if (!refusals_done) {
      std::string ref_err;
      if (!run_refusals(rt, args, approx_buf, cand_ids_buf, cand_logits_buf, ctl_buf, scratch_buf, guard, fill,
                        ctl_init.data(), ref_err)) {
        return fail(ref_err);
      }
      refusals_done = true;
    }

    memset(approx_buf.data(), (int)fill, approx_buf.byte_len);
    memset(cand_ids_buf.data(), (int)fill, cand_ids_buf.byte_len);
    memset(cand_logits_buf.data(), (int)fill, cand_logits_buf.byte_len);
    memset(ctl_buf.data(), (int)fill, ctl_buf.byte_len);
    memcpy(ctl_buf.data() + guard, ctl_init.data(), sizeof(SpkStepCtl));
    memset(scratch_buf.data(), (int)fill, scratch_buf.byte_len);
    rt->err[0] = '\0';

    const SpkStatus st = spk_head_q2_screen(rt, &args);
    if (st != (SpkStatus)SPK_OK || rt->err[0] != '\0') {
      return fail("case " + std::to_string(c) + ": status " + std::to_string(st) + ": " + rt->err);
    }
    if (memcmp(weight_arena.data(), weight_copy.data(), arena_bytes) != 0 ||
        memcmp(x_buf.data(), x_copy.data(), hdr.x_bytes) != 0) {
      return fail("case " + std::to_string(c) + ": read-only input modified");
    }

    const uint8_t scratch_ok =
        (check_all_byte(scratch_buf.data(), guard, fill) &&
         check_all_byte(scratch_buf.data() + guard + (size_t)SPK_SCREEN_SCRATCH_BYTES, guard, fill))
            ? 1u
            : 0u;

    out.write((const char*)approx_buf.data(), (std::streamsize)approx_buf.byte_len);
    out.write((const char*)cand_ids_buf.data(), (std::streamsize)cand_ids_buf.byte_len);
    out.write((const char*)cand_logits_buf.data(), (std::streamsize)cand_logits_buf.byte_len);
    out.write((const char*)ctl_buf.data(), (std::streamsize)ctl_buf.byte_len);
    out.write((const char*)&scratch_ok, 1);
  }

  if (pos != raw.size()) return fail("trailing bytes in inputs");
  out.close();
  return out ? 0 : fail("cannot write output");
}

// SPDX-License-Identifier: Apache-2.0
// Standalone CPU host-validation probe for spk_m2_draft_head_screen
// (sole target test ID: m2_l1::malformed_calls_are_rejected).
//
// Compiles the verbatim source-pinned host validation prefix from
// crates/sparkplug-cuda/kernels/l1_draft_screen.cu isolated immediately before
// compute setup (`ScreenP sp = {}`) with a counted compute-boundary marker.
// This probe knows no expected statuses or diagnostics; check.py owns all
// independently frozen expectations and checks.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "api.h"
#include <cuda_emu.h>
#include "sparkplug_m2.h"

namespace {

constexpr uint32_t kV = 64u;
constexpr uint32_t kD = 64u;
constexpr uint32_t kCaseRows = 1u;
constexpr uint32_t kCap = 8u;
constexpr float kMargin = 2.0f;
constexpr size_t kGuardBytes = 512u;

struct ComputeMarker {
  uint64_t calls = 0;
  uint64_t launches = 0;
  uint32_t v = 0, d = 0, rows = 0, cap = 0;
  uint32_t tiles = 0, groups32 = 0, groups64 = 0, entry_rows = 0;
  uint64_t stride = 0, codes_bytes = 0, params_bytes = 0;
};

ComputeMarker g_marker;

SpkStatus l1_validation_compute_marker(
    SpkRt* rt, const SpkHeadArgs* a,
    uint32_t v, uint32_t d, uint32_t rows, uint32_t cap,
    uint32_t tiles, uint32_t groups32, uint32_t groups64,
    uint64_t stride, uint64_t codes_bytes, uint64_t params_bytes,
    uint32_t entry_rows) {
  (void)rt;
  (void)a;
  ++g_marker.calls;
  g_marker.v = v;
  g_marker.d = d;
  g_marker.rows = rows;
  g_marker.cap = cap;
  g_marker.tiles = tiles;
  g_marker.groups32 = groups32;
  g_marker.groups64 = groups64;
  g_marker.stride = stride;
  g_marker.codes_bytes = codes_bytes;
  g_marker.params_bytes = params_bytes;
  g_marker.entry_rows = entry_rows;
  return SPK_OK;
}

}  // namespace

#include L1_PREFIX_INC

namespace {

float f32_from_bits(uint32_t bits) {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

struct GuardedBuf {
  std::vector<uint8_t> raw;
  std::vector<uint8_t> snap;
  size_t payload_offset = 0;
  size_t payload_bytes = 0;

  void init(size_t bytes, uint8_t fill) {
    payload_bytes = bytes;
    raw.assign(kGuardBytes + 16u + bytes + kGuardBytes, fill);
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data()) + kGuardBytes;
    const uintptr_t aligned_addr = (base + 15u) & ~static_cast<uintptr_t>(15u);
    payload_offset = static_cast<size_t>(aligned_addr - reinterpret_cast<uintptr_t>(raw.data()));
    snap = raw;
  }

  uint8_t* ptr() { return raw.data() + payload_offset; }
  const uint8_t* cptr() const { return raw.data() + payload_offset; }
  void snapshot() { snap = raw; }

  size_t payload_writes() const {
    size_t n = 0;
    for (size_t i = payload_offset; i < payload_offset + payload_bytes; ++i)
      if (raw[i] != snap[i]) ++n;
    return n;
  }

  size_t guard_writes() const {
    size_t n = 0;
    for (size_t i = 0; i < payload_offset; ++i)
      if (raw[i] != snap[i]) ++n;
    for (size_t i = payload_offset + payload_bytes; i < raw.size(); ++i)
      if (raw[i] != snap[i]) ++n;
    return n;
  }
};

struct CaseCall {
  const char* name;
  SpkHeadArgs args;
};

void print_json_string(const char* s) {
  std::putchar('"');
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
    if (*p == '"' || *p == '\\') {
      std::putchar('\\');
      std::putchar(static_cast<int>(*p));
    } else if (*p < 0x20u) {
      std::printf("\\u%04x", static_cast<unsigned>(*p));
    } else {
      std::putchar(static_cast<int>(*p));
    }
  }
  std::putchar('"');
}

int fail(const char* what) {
  std::fprintf(stderr, "l1_validation probe: %s\n", what);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return fail("expected one FILL byte argument (0..255)");
  char* end = nullptr;
  const long fill_long = std::strtol(argv[1], &end, 10);
  if (!end || *end != '\0' || fill_long < 0 || fill_long > 255)
    return fail("invalid FILL byte argument");
  const uint8_t fill = static_cast<uint8_t>(fill_long);

  emu::require_build();
  SpkRt* rt = emu::runtime(1);

  const uint64_t stride = spk_up(static_cast<uint64_t>(kD / 32u) * 296u, 128u);
  const uint64_t head_bytes = static_cast<uint64_t>(kV / 16u) * stride;
  const uint64_t codes_bytes = static_cast<uint64_t>(kV) * kD / 4u;
  const uint64_t params_bytes = static_cast<uint64_t>(kV) * kD / 16u;

  GuardedBuf head, q2_codes, q2_params, shortlist, x, approx, cand_ids, cand_logits, argmax_out, ctl;
  head.init(static_cast<size_t>(head_bytes), fill);
  q2_codes.init(static_cast<size_t>(codes_bytes), fill);
  q2_params.init(static_cast<size_t>(params_bytes), fill);
  shortlist.init(static_cast<size_t>(kV) * sizeof(uint32_t), fill);
  x.init(static_cast<size_t>(kCaseRows) * kD * sizeof(uint16_t), fill);
  approx.init(static_cast<size_t>(kCaseRows) * (kV + SPK_M2_SCREEN_BLOCKS) * sizeof(float), fill);
  cand_ids.init(static_cast<size_t>(kCaseRows) * kCap * sizeof(uint32_t), fill);
  cand_logits.init(static_cast<size_t>(kCaseRows) * kCap * sizeof(float), fill);
  argmax_out.init(static_cast<size_t>(kCaseRows) * sizeof(uint32_t), fill);
  ctl.init(sizeof(SpkStepCtl), fill);
  {
    SpkStepCtl c = {};
    for (int i = 0; i < 8; ++i) c.cand_count[i] = 7u;
    std::memcpy(ctl.ptr(), &c, sizeof c);
    ctl.snapshot();
  }

  GuardedBuf* const bufs[] = {
      &head, &q2_codes, &q2_params, &shortlist, &x,
      &approx, &cand_ids, &cand_logits, &argmax_out, &ctl,
  };

  SpkHeadArgs ok = {};
  ok.head.dev = head.cptr();
  ok.head.bytes = head_bytes;
  ok.head.format = SPK_FMT_INT4G32_T16;
  ok.head.n = kV;
  ok.head.k = kD;
  ok.head.group = 32u;
  ok.head.tile_rows = 16u;
  ok.head.stride_bytes = stride;

  ok.q2_codes.dev = q2_codes.cptr();
  ok.q2_codes.bytes = codes_bytes;
  ok.q2_codes.format = SPK_FMT_Q2G64_CODES;
  ok.q2_codes.n = kV;
  ok.q2_codes.k = kD;
  ok.q2_codes.group = 64u;
  ok.q2_codes.tile_rows = 16u;

  ok.q2_params.dev = q2_params.cptr();
  ok.q2_params.bytes = params_bytes;
  ok.q2_params.format = SPK_FMT_Q2G64_PARAMS;
  ok.q2_params.n = kV;
  ok.q2_params.k = kD;
  ok.q2_params.group = 64u;
  ok.q2_params.tile_rows = 16u;

  ok.shortlist = reinterpret_cast<const uint32_t*>(shortlist.cptr());
  ok.x = x.cptr();
  ok.approx = approx.ptr();
  ok.cand_ids = reinterpret_cast<uint32_t*>(cand_ids.ptr());
  ok.cand_logits = reinterpret_cast<float*>(cand_logits.ptr());
  ok.argmax_out = reinterpret_cast<uint32_t*>(argmax_out.ptr());
  ok.ctl = reinterpret_cast<SpkStepCtl*>(ctl.ptr());
  ok.margin = kMargin;
  ok.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX;
  ok.rows = kCaseRows;
  ok.cap = kCap;
  ok.row_sel = SPK_ROWS_ALL;

  auto with = [&](const char* name, auto mutate) -> CaseCall {
    SpkHeadArgs a = ok;
    mutate(a);
    return CaseCall{name, a};
  };

  // Exact 21-call order of m2_l1::malformed_calls_are_rejected:
  // leading valid endpoint, 18 Invalid vectors, x+2 Unsupported vector, trailing valid endpoint.
  std::vector<CaseCall> calls;
  calls.push_back(CaseCall{"valid_before", ok});
  calls.push_back(with("ops_full_argmax", [](SpkHeadArgs& a) { a.ops = SPK_HEAD_FULL | SPK_HEAD_ARGMAX; }));
  calls.push_back(with("ops_screen_and_full", [](SpkHeadArgs& a) { a.ops = SPK_HEAD_SCREEN | SPK_HEAD_FULL; }));
  calls.push_back(with("rows_5", [](SpkHeadArgs& a) { a.rows = 5u; }));
  calls.push_back(with("rows_0", [](SpkHeadArgs& a) { a.rows = 0u; }));
  calls.push_back(with("cap_513", [](SpkHeadArgs& a) { a.cap = 513u; }));
  calls.push_back(with("cap_0", [](SpkHeadArgs& a) { a.cap = 0u; }));
  calls.push_back(with("margin_neg1", [](SpkHeadArgs& a) { a.margin = -1.0f; }));
  calls.push_back(with("margin_nan", [](SpkHeadArgs& a) { a.margin = f32_from_bits(0x7FC00000u); }));
  calls.push_back(with("margin_inf", [](SpkHeadArgs& a) { a.margin = f32_from_bits(0x7F800000u); }));
  calls.push_back(with("approx_null", [](SpkHeadArgs& a) { a.approx = nullptr; }));
  calls.push_back(with("cand_ids_null", [](SpkHeadArgs& a) { a.cand_ids = nullptr; }));
  calls.push_back(with("row_sel_commit", [](SpkHeadArgs& a) { a.row_sel = SPK_ROWS_COMMIT; }));
  calls.push_back(with("q2_codes_short", [](SpkHeadArgs& a) { a.q2_codes.bytes = 16u; }));
  calls.push_back(with("q2_params_bad_format", [](SpkHeadArgs& a) { a.q2_params.format = 0u; }));
  calls.push_back(with("head_raw_bf16", [](SpkHeadArgs& a) { a.head.format = SPK_FMT_RAW_BF16; }));
  calls.push_back(with("head_padded_stride", [](SpkHeadArgs& a) { a.head.stride_bytes += 128u; }));
  calls.push_back(with("head_n_72", [](SpkHeadArgs& a) { a.head.n = 72u; }));
  calls.push_back(with("head_k_96", [](SpkHeadArgs& a) { a.head.k = 96u; }));
  calls.push_back(with("x_misaligned_plus2", [](SpkHeadArgs& a) {
    a.x = static_cast<const uint8_t*>(a.x) + 2;
  }));
  calls.push_back(CaseCall{"valid_after", ok});

  for (size_t idx = 0; idx < calls.size(); ++idx) {
    for (GuardedBuf* b : bufs) b->snapshot();
    SpkHeadArgs before_args = {};
    std::memcpy(&before_args, &calls[idx].args, sizeof before_args);
    rt->err[0] = '\0';
    const uint64_t calls_before = g_marker.calls;
    const uint64_t launches_before = g_marker.launches;

    const SpkStatus st = spk_m2_draft_head_screen(rt, &calls[idx].args);

    const uint64_t marker_delta = g_marker.calls - calls_before;
    const uint64_t launches_delta = g_marker.launches - launches_before;
    size_t payload_writes = 0;
    size_t guard_writes = 0;
    for (const GuardedBuf* b : bufs) {
      payload_writes += b->payload_writes();
      guard_writes += b->guard_writes();
    }
    const int args_mutated = (std::memcmp(&before_args, &calls[idx].args, sizeof before_args) != 0) ? 1 : 0;

    std::printf(
        "{\"index\":%zu,\"case\":", idx);
    print_json_string(calls[idx].name);
    std::printf(
        ",\"status\":%d,\"marker_delta\":%llu,\"marker_total\":%llu,"
        "\"launches_delta\":%llu,\"payload_writes\":%zu,\"guard_writes\":%zu,"
        "\"args_mutated\":%d,\"geometry\":",
        static_cast<int>(st),
        static_cast<unsigned long long>(marker_delta),
        static_cast<unsigned long long>(g_marker.calls),
        static_cast<unsigned long long>(launches_delta),
        payload_writes,
        guard_writes,
        args_mutated);
    if (marker_delta > 0u) {
      std::printf(
          "[%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%u]",
          static_cast<unsigned>(g_marker.v),
          static_cast<unsigned>(g_marker.d),
          static_cast<unsigned>(g_marker.rows),
          static_cast<unsigned>(g_marker.cap),
          static_cast<unsigned>(g_marker.tiles),
          static_cast<unsigned>(g_marker.groups32),
          static_cast<unsigned>(g_marker.groups64),
          static_cast<unsigned long long>(g_marker.stride),
          static_cast<unsigned long long>(g_marker.codes_bytes),
          static_cast<unsigned long long>(g_marker.params_bytes),
          static_cast<unsigned>(g_marker.entry_rows));
    } else {
      std::fputs("null", stdout);
    }
    std::fputs(",\"err\":", stdout);
    print_json_string(rt->err);
    std::fputs("}\n", stdout);
  }

  return (std::fflush(stdout) == 0 && !std::ferror(stdout)) ? 0 : fail("stdout write error");
}

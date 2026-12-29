// SPDX-License-Identifier: Apache-2.0
#include "ue8m0x2.h"
#include "vectors.h"

namespace {
using U = uint32_t;
using Pair = uint16_t;
static_assert(sizeof(float) == 4);

// Index bits: 1 for upward, 2 for finite saturation.
constexpr Pair (*fp[])(U, U) = {
    emu::cvt_rz_ue8m0x2_f32, emu::cvt_rp_ue8m0x2_f32,
    emu::cvt_rz_satfinite_ue8m0x2_f32, emu::cvt_rp_satfinite_ue8m0x2_f32};
constexpr Pair (*bf[])(U) = {
    emu::cvt_rz_ue8m0x2_bf16x2, emu::cvt_rp_ue8m0x2_bf16x2,
    emu::cvt_rz_satfinite_ue8m0x2_bf16x2, emu::cvt_rp_satfinite_ue8m0x2_bf16x2};
}  // namespace

int main() {
  auto in = scales::inputs();
  if (in.size() != scales::floats + scales::halves + scales::pairs) return 2;
  std::vector<scales::Output> out;
  for (U i = 0; i < in.size(); ++i) {
    const auto [a, b] = in[i];
    if (i < scales::floats) {
      out.push_back({fp[0](a, b), fp[1](a, b), fp[2](a, b), fp[3](a, b)});
    } else if (i < scales::floats + scales::halves) {
      const U x = (a & 0xffff0000u) | (b >> 16);
      out.push_back({bf[0](x), bf[1](x), bf[2](x), bf[3](x)});
    } else {
      out.push_back({emu::cvt_rn_bf16x2_ue8m0x2(Pair(a)), 0, 0, 0});
    }
  }
#ifdef SWAP_OUTPUT
  for (U i = 0; i < out.size(); ++i) {
    auto& p = out[i];
    if (i < scales::floats + scales::halves) {
      auto reverse = [](U v) { return (v & 255u) << 8 | (v >> 8); };
      p = {reverse(p.rz), reverse(p.rp), reverse(p.rz_sat), reverse(p.rp_sat)};
    } else {
      p.rz = p.rz << 16 | p.rz >> 16;
    }
  }
#endif
  return scales::emit(out);
}

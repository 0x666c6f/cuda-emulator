// SPDX-License-Identifier: Apache-2.0
#include "packet.h"
#include "e4m3x2.h"
#include "e5m2x2.h"
#include "tensor_inputs.h"

int main() {
  U singles;
  std::vector<Pair> in;
  if (!read_inputs(singles, in)) return 2;
  std::vector<Pair> out(in.size());
  for (U i = 0; i < in.size(); ++i) {
    const auto [a, b] = in[i];
    if (i < singles)
      out[i] = {emu::cvt_rn_satfinite_e4m3x2_f32(a, b), emu::cvt_rn_satfinite_e5m2x2_f32(a, b)};
    else if (i < singles + halves)
      out[i] = {emu::cvt_rn_satfinite_e4m3x2_f16x2(a), emu::cvt_rn_satfinite_e5m2x2_f16x2(a)};
    else {
      const U half = emu::tensor_inputs::e4m3x2_to_f16x2(a | 0xff7f0000u);
      if (half != emu::cvt_rn_f16x2_e4m3x2(uint16_t(a))) return 3;
      out[i] = {half, emu::cvt_rn_f16x2_e5m2x2(uint16_t(a))};
    }
  }
#ifdef SWAP_OUTPUT
  for (U i = 0; i < out.size(); ++i) {
    const unsigned shift = i < singles + halves ? 8 : 16;
    const U mask = (1u << shift) - 1;
    auto reverse = [=](U v) { return (v & mask) << shift | (v >> shift); };
    out[i] = {reverse(out[i].x), reverse(out[i].y)};
  }
#endif
  return write_outputs(out);
}

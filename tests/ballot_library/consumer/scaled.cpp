// SPDX-License-Identifier: Apache-2.0
#include "scaled.h"

#include <utility>

#include "cuda_builtins.h"
#include "mma_gb10.h"
#include "mxf4_emu.h"

namespace {
using Call = void (*)(Fragments&);
template <uint32_t I>
void e4m3(Fragments& f) {
  constexpr Selector s = e4m3_selector(I);
  emu::mma_gb10::e4m3<s.byte_a, s.thread_a, s.byte_b, s.thread_b>(f.c, f.a, f.b, f.scale_a, f.scale_b);
}
template <uint32_t I>
void mxfp4(Fragments& f) {
  constexpr Selector s = mxfp4_selector(I);
  p1::mma_mxf4_fragments<s.byte_a, s.thread_a, s.byte_b, s.thread_b>(f.c, f.a, f.b, f.scale_a, f.scale_b);
}
template <uint32_t... I>
void call_e4m3(uint32_t selector, Fragments& f, std::integer_sequence<uint32_t, I...>) {
  static constexpr Call all[] = {e4m3<I>...};
  all[selector](f);
}
template <uint32_t... I>
void call_mxfp4(uint32_t selector, Fragments& f, std::integer_sequence<uint32_t, I...>) {
  static constexpr Call all[] = {mxfp4<I>...};
  all[selector](f);
}
}  // namespace

void NAME(SIDE, _e4m3)(uint32_t selector, Fragments& f) { call_e4m3(selector, f, std::make_integer_sequence<uint32_t, kE4M3>()); }
void NAME(SIDE, _mxfp4)(uint32_t selector, Fragments& f) { call_mxfp4(selector, f, std::make_integer_sequence<uint32_t, kMxfp4>()); }
int* NAME(SIDE, _rounding)() { return &p1::emu_rounding; }

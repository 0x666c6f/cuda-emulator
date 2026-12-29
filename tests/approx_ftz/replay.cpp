// SPDX-License-Identifier: Apache-2.0
#include "approx_capture.h"
#include <cstdio>
#include <vector>

using U = uint32_t;

int main() {
  std::vector<unsigned char> data;
  auto put = [&](U v) {
    for (int i = 0; i < 32; i += 8) data.push_back(static_cast<unsigned char>(v >> i));
  };
  auto kind = [](U b, U c) { return b == 127 || b == 128 ? 2u : (b+c)%3; };
  auto value = [](U b, U c) { return b ? b*31 + c*17 : 0xfffffffdu; };
  auto emit = [&](U b) {
    for (U c = 0; c < 3; ++c) {
      put(b); put(c); put(kind(b,c)); put(value(b,c));
      if (kind(b,c) == 2)
        for (U f = 0; f < 8; ++f) put(value(b,c) + f);
    }
  };
  emit(127); emit(128);
  for (U b = 0; b < 512; ++b) if (b != 127 && b != 128) emit(b);

  emu::approx_detail::Capture<3> t;
  U out = 42;
  if (t.lookup(0,0,out) || !t.load(data.data(), data.size())) return 1;
  for (U b = 0; b < 512; ++b) {
    for (U c = 0; c < 3; ++c) {
      for (U f = 0; f < 8; ++f) {
        U want = value(b,c);
        if (kind(b,c) == 1) want += value(128 - (b%2),c) + f;
        if (kind(b,c) == 2) want += f;
        if (!t.lookup((b << 23) | f,c,out) || out != want) return 2;
      }
    }
  }
  out = 42;
  if (t.lookup(8,0,out) || t.lookup(0,3,out) || out != 42) return 3;
  // Bad bin, wrong channel, non-raw base, bad first word, unknown kind.
  for (unsigned offset : {0, 4, 8, 16, 6*48+8}) {
    data[offset] ^= 1u << (offset == 8 ? 1 : 7);
    if (t.load(data.data(), data.size()) || t.lookup(0,0,out) || out != 42) return 4;
    data[offset] ^= 1u << (offset == 8 ? 1 : 7);
  }
  if (t.load(data.data(), data.size()-1)) return 5;
  data.push_back(1);
  if (t.load(data.data(), data.size()) || t.lookup(0,0,out)) return 6;
  std::puts("12288 synthetic words, 7 damaged streams rejected");
}

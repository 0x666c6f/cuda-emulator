// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for tex and tld4 of PTX, over the texture objects of texture.h. Not for use by hand. docs/INLINE_PTX.md has the rules.
#ifndef CUDA_EMU_PTX_TEXTURE_H
#define CUDA_EMU_PTX_TEXTURE_H

#include "cuda_emu.h"
#include "cuda_fp16.h"
#include "texture.h"

namespace emu::ptx::texture {
using emu::Detail;
using emu::Shape;
struct Words {
  uint32_t word[4];
  uint16_t half[4];  // .f16: each word as FP32, to nearest even
  bool resident;
};

/* The layer, the texel of Fetch or the component of Gather is in `layer`. The gradients are for one, two or three dimensions. */
inline Words read(uint64_t object, Shape shape, Detail detail, int32_t layer, const float (&at)[3], float level = 0, const float (&dx)[3] = {}, const float (&dy)[3] = {}) {
  running_lane();
  TextureRead r;
  r.shape = shape, r.detail = detail, r.layer = layer, r.level = level;
  for (int i = 0; i < 3; ++i) r.at[i] = at[i], r.dx[i] = dx[i], r.dy[i] = dy[i];
  const Texel t = read_texture(object, r);
  Words w;
  for (int i = 0; i < 4; ++i) w.word[i] = t.word[i], w.half[i] = bits<uint16_t>(__float2half_rn(bits<float>(t.word[i])));
  w.resident = t.resident;
  return w;
}
}  // namespace emu::ptx::texture

#endif

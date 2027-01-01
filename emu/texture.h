/* texture.h — CUDA arrays and texture objects: what the device functions of texture_indirect_functions.h read.
 *
 * The rules are those of a GB10 (tests/texture has its answers): where a coordinate lands, how many bits a weight has, how
 * texels are cut and rounded when they are blended. docs/CUDA_SCOPE.md has them in words. What is not there stops. */
#ifndef CUDA_EMU_TEXTURE_H
#define CUDA_EMU_TEXTURE_H

#include <stddef.h>
#include <stdint.h>

#include "texture_types.h"

namespace emu {

enum class Shape { Fetch, D1, D2, D3, Layered1, Layered2, Gather, Cube, LayeredCube };
enum class Detail { Base, Level, Gradient }; // which mipmap level: the first, the one asked for, the one the derivatives give

struct TextureRead {
  Shape shape;
  Detail detail = Detail::Base;
  float at[3] = {0, 0, 0};
  int32_t layer = 0; // the texel of Fetch, the component of Gather too
  float level = 0;
  float dx[3] = {0, 0, 0}, dy[3] = {0, 0, 0};
  /* What only PTX has, and tests/texture_modes holds to a GB10: an offset in texels, -8 to 7, and with `whole` the coordinates `texel` in place of `at`. */
  int32_t offset[3] = {0, 0, 0}, texel[3] = {0, 0, 0};
  bool whole = false;
};
struct Texel {
  uint32_t word[4];
  bool resident;
};
/* The four registers of the instruction. A name that does not live stops the process. */
Texel read_texture(cudaTextureObject_t object, const TextureRead& read);
/* tex.2dms and tex.a2dms of PTX, which tests/texture_multisample holds to a GB10: CUDA makes no multisample array, and over the texture objects that it
 * makes these give sample 0 of the texel (x, y) of the first level and of the layer, as a read without filter, address mode or offset would, with the read
 * mode and the format of the object. Any other sample, a place or a layer outside, a volume, a cubemap, a layered line and linear memory give 0. A plain
 * line or plane has layer 0 alone, a line y 0; one for tex2Dgather or of a mipmapped array takes every layer below 2,048 as layer 0. tex.2dms has the
 * coordinates {sample, x, y, -}, and tex.a2dms {sample, layer, x, y}. The predicate is true. A resource view stops. */
Texel read_multisample(cudaTextureObject_t object, int32_t sample, int32_t layer, int32_t x, int32_t y);
/* cudaMemcpy3D where one side or both are CUDA arrays. The runtime has checked the direction, and records the error. */
cudaError_t copy_with_arrays(const cudaMemcpy3DParms* p);

} // namespace emu

#endif

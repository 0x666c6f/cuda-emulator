/* channel_descriptor.h — in place of the toolkit's: the format of a texel by the name of its type. The formats beyond whole integers and
 * floats (normalized, planar, compressed) are not there. */
#ifndef CUDA_EMU_CHANNEL_DESCRIPTOR_H
#define CUDA_EMU_CHANNEL_DESCRIPTOR_H

#include "texture_types.h"
#include "vector_types.h"

template <class T> inline cudaChannelFormatDesc cudaCreateChannelDesc() { return cudaCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKindNone); }
#define CUDA_EMU_CHANNEL(T, bits, count, kind)                              \
  template <> inline cudaChannelFormatDesc cudaCreateChannelDesc<T>() {     \
    return cudaCreateChannelDesc(bits, count > 1 ? bits : 0, count > 2 ? bits : 0, count > 2 ? bits : 0, cudaChannelFormatKind##kind); \
  }
#define CUDA_EMU_CHANNELS(T, V, bits, kind) \
  CUDA_EMU_CHANNEL(T, bits, 1, kind)        \
  CUDA_EMU_CHANNEL(V##1, bits, 1, kind)     \
  CUDA_EMU_CHANNEL(V##2, bits, 2, kind)     \
  CUDA_EMU_CHANNEL(V##4, bits, 4, kind)
#ifdef __CHAR_UNSIGNED__
CUDA_EMU_CHANNEL(char, 8, 1, Unsigned)
#else
CUDA_EMU_CHANNEL(char, 8, 1, Signed)
#endif
CUDA_EMU_CHANNELS(signed char, char, 8, Signed)
CUDA_EMU_CHANNELS(unsigned char, uchar, 8, Unsigned)
CUDA_EMU_CHANNELS(short, short, 16, Signed)
CUDA_EMU_CHANNELS(unsigned short, ushort, 16, Unsigned)
CUDA_EMU_CHANNELS(int, int, 32, Signed)
CUDA_EMU_CHANNELS(unsigned int, uint, 32, Unsigned)
CUDA_EMU_CHANNELS(float, float, 32, Float)
#undef CUDA_EMU_CHANNELS
#undef CUDA_EMU_CHANNEL

static inline cudaChannelFormatDesc cudaCreateChannelDescHalf() { return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf1() { return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf2() { return cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat); }
static inline cudaChannelFormatDesc cudaCreateChannelDescHalf4() { return cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat); }

#endif

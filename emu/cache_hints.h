// SPDX-License-Identifier: Apache-2.0
// The loads and stores with a cache hint, for cuda_builtins.h with CUDA_EMU_ENABLE_CACHE_HINTS. As in CUDA, one function for each type and no template, so a pointer converts as in any call.
// The headers of the 16-bit numbers and cuda_builtins.h come in any order and all include this, so there is no guard around the file. Each part comes once, as soon as its types are there.
#ifdef CUDA_EMU_CACHE_HINTS
#ifndef CUDA_EMU_HINTS
namespace emu {
/* A device has these in global memory alone, at a multiple of the size. There is no cache here, so the hint changes nothing. */
template <class T>
__forceinline__ void hinted_access(const T* p, const char* wrong, const char* memory, const char* weight) {
  if (!B.cur || B.cur->state != RUN || !p || uintptr_t(p) % sizeof(T)) stop(wrong);
  if (in_shared(p) || in_local(p)) stop(memory);
  if (weight && B.weight_bytes && (uintptr_t(p) - uintptr_t(B.weights) < B.weight_bytes || uintptr_t(B.weights) - uintptr_t(p) < sizeof(T))) stop(weight);
}
}  // namespace emu
#define CUDA_EMU_LOAD(name, T)                                                                                                                   \
  static inline T name(const T* ptr) {                                                                                                           \
    emu::hinted_access(ptr, #name " needs a running lane and an aligned address", #name " of an address that is not in global memory", nullptr); \
    return *ptr;                                                                                                                                 \
  }
#define CUDA_EMU_STORE(name, T)                                                                                                        \
  static inline void name(T* ptr, T value) {                                                                                           \
    emu::hinted_access(ptr, #name " needs a running lane and an aligned address", #name " to an address that is not in global memory", \
                       #name " to read-only weights");                                                                                 \
    *ptr = value;                                                                                                                      \
  }
#define CUDA_EMU_HINTS(T)   \
  CUDA_EMU_LOAD(__ldca, T)  \
  CUDA_EMU_LOAD(__ldcg, T)  \
  CUDA_EMU_LOAD(__ldcs, T)  \
  CUDA_EMU_LOAD(__ldcv, T)  \
  CUDA_EMU_LOAD(__ldlu, T)  \
  CUDA_EMU_STORE(__stcg, T) \
  CUDA_EMU_STORE(__stcs, T) \
  CUDA_EMU_STORE(__stwb, T) \
  CUDA_EMU_STORE(__stwt, T)
CUDA_EMU_HINTS(char)
CUDA_EMU_HINTS(signed char)
CUDA_EMU_HINTS(unsigned char)
CUDA_EMU_HINTS(short)
CUDA_EMU_HINTS(unsigned short)
CUDA_EMU_HINTS(int)
CUDA_EMU_HINTS(unsigned int)
CUDA_EMU_HINTS(long)
CUDA_EMU_HINTS(unsigned long)
CUDA_EMU_HINTS(long long)
CUDA_EMU_HINTS(unsigned long long)
CUDA_EMU_HINTS(float)
CUDA_EMU_HINTS(double)
#ifdef CUDA_EMU_ENABLE_VECTORS
CUDA_EMU_HINTS(char2)
CUDA_EMU_HINTS(char4)
CUDA_EMU_HINTS(uchar2)
CUDA_EMU_HINTS(uchar4)
CUDA_EMU_HINTS(short2)
CUDA_EMU_HINTS(short4)
CUDA_EMU_HINTS(ushort2)
CUDA_EMU_HINTS(ushort4)
CUDA_EMU_HINTS(int2)
CUDA_EMU_HINTS(int4)
CUDA_EMU_HINTS(uint2)
CUDA_EMU_HINTS(uint4)
CUDA_EMU_HINTS(longlong2)
CUDA_EMU_HINTS(ulonglong2)
CUDA_EMU_HINTS(float2)
CUDA_EMU_HINTS(float4)
CUDA_EMU_HINTS(double2)
#else  // the few that a file has without the switch
CUDA_EMU_HINTS(uint2)
CUDA_EMU_HINTS(uint4)
CUDA_EMU_HINTS(float2)
CUDA_EMU_HINTS(float4)
#ifdef CUDA_EMU_SHORT2
CUDA_EMU_HINTS(short2)
#endif
#endif
#endif
#if defined(CUDA_EMU_HAS_HALF) && !defined(CUDA_EMU_HALF_HINTS)
#define CUDA_EMU_HALF_HINTS
CUDA_EMU_HINTS(half)
#endif
#if defined(CUDA_EMU_HAS_HALF2) && !defined(CUDA_EMU_HALF2_HINTS)
#define CUDA_EMU_HALF2_HINTS
CUDA_EMU_HINTS(__half2)
#endif
#if defined(CUDA_EMU_HAS_BF16) && !defined(CUDA_EMU_BF16_HINTS)
#define CUDA_EMU_BF16_HINTS
CUDA_EMU_HINTS(__nv_bfloat16)
CUDA_EMU_HINTS(__nv_bfloat162)
#endif
#endif

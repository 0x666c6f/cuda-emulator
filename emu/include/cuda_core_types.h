/* cuda_core_types.h — the part of cuda_runtime.h that a kernel needs: qualifiers, vector types and dim3, without
 * the host's runtime API. cuda_runtime.h has it all. The emulator's own headers take only this part if
 * CUDA_EMU_CORE_TYPES_ONLY is defined, so that a change of the API does not compile such a file again.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef CUDA_EMU_CUDA_CORE_TYPES_H
#define CUDA_EMU_CUDA_CORE_TYPES_H

#include <stddef.h>
#include <stdint.h>

#define __host__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define CUDA_EMU_CDIM_STR1(x) #x
#define CUDA_EMU_CDIM_STR(x) CUDA_EMU_CDIM_STR1(x)
#define CUDA_EMU_CDIM_3(x, y, z, ...) ".cuda_emu_cdim." CUDA_EMU_CDIM_STR(x) "." CUDA_EMU_CDIM_STR(y) "." CUDA_EMU_CDIM_STR(z)
#define __cluster_dims__(...) __attribute__((section(CUDA_EMU_CDIM_3(__VA_ARGS__, 1, 1))))
#define __align__(n) __attribute__((aligned(n)))
#ifdef CUDA_EMU_NVCC /* as CUDA: a kernel may be static or extern "C", and another file may launch it */
#define __global__ __attribute__((__unused__))
#define __managed__
#define __maxnreg__(n)
#define __no_return__ __attribute__((__noreturn__))
#define __inline_hint__
#define __nv_pure__ __attribute__((__pure__))
#else
#define __global__ static
#endif
#ifdef CUDA_EMU_MARK_CONSTANTS /* for tools/constant_memory.py */
#define __grid_constant__ __cuda_emu_grid_constant__
#define __constant__ __cuda_emu_constant__
#else
#define __grid_constant__ /* a parameter that each lane only reads */
#endif
#define __shared__ thread_local /* one block at a time per host thread, all its fibers on that thread */
#ifndef __constant__
#define __constant__
#endif

#if defined(CUDA_EMU_ENABLE_TEXTURES) && !defined(CUDA_EMU_ENABLE_VECTORS) /* a texture read gives any of them */
#define CUDA_EMU_ENABLE_VECTORS
#endif
#ifdef CUDA_EMU_ENABLE_VECTORS /* all vector types and make_ functions of CUDA, aligned as CUDA has them */
#include "vector_types.h"
#include "vector_functions.h"
#else
struct uint2 { uint32_t x, y; };
struct uint3 { uint32_t x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static inline struct uint2 make_uint2(uint32_t x, uint32_t y) { struct uint2 v = {x, y}; return v; }
static inline struct float2 make_float2(float x, float y) { struct float2 v = {x, y}; return v; }
#endif

#include "dim3.h"
#if defined(__cplusplus) && !defined(CUDA_EMU_VECTOR_TYPES_H)
constexpr dim3::dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
constexpr dim3::operator uint3() const { return uint3{x, y, z}; }
#endif

#endif

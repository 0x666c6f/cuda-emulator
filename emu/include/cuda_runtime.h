/* cuda_runtime.h — in place of the toolkit's, which a machine without CUDA does not have:
 * API 1 qualifiers, vector/launch types, the host runtime core (cuda_runtime_api.h),
 * and CUDA's C++ typed allocation wrappers. */
#ifndef CUDA_EMU_CUDA_RUNTIME_H
#define CUDA_EMU_CUDA_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include "cuda_runtime_api.h"

#define __host__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __global__ static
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

struct dim3 {
  uint32_t x, y, z;
#ifdef __cplusplus
  constexpr dim3(uint32_t x_ = 1, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
#endif
};
#endif

/* The numbers are CUDA's. */
enum {
  cudaLaunchAttributeClusterDimension = 4,
  cudaLaunchAttributeClusterSchedulingPolicyPreference = 5,
  cudaLaunchAttributeProgrammaticStreamSerialization = 6,
  cudaLaunchAttributePriority = 8,
  cudaLaunchAttributePreferredClusterDimension = 11,
  cudaLaunchAttributePortableClusterSizeMode = 17
};
enum cudaClusterSchedulingPolicy { cudaClusterSchedulingPolicyDefault, cudaClusterSchedulingPolicySpread, cudaClusterSchedulingPolicyLoadBalancing };
typedef enum cudaLaunchAttributePortableClusterMode {
  cudaLaunchPortableClusterModeDefault,
  cudaLaunchPortableClusterModeRequirePortable,
  cudaLaunchPortableClusterModeAllowNonPortable
} cudaLaunchAttributePortableClusterMode;
struct cudaLaunchAttribute {
  int id;
  union {
    char pad[64];
    int programmaticStreamSerializationAllowed, priority;
    struct { unsigned int x, y, z; } clusterDim, preferredClusterDim;
    enum cudaClusterSchedulingPolicy clusterSchedulingPolicyPreference;
    cudaLaunchAttributePortableClusterMode portableClusterSizeMode;
  } val;
};
struct cudaLaunchConfig_t {
  struct dim3 gridDim, blockDim;
  size_t dynamicSmemBytes;
  cudaStream_t stream;
  struct cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};

#ifdef __cplusplus
template <class T>
static inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
  return ::cudaMalloc((void**)(void*)devPtr, size);
}

template <class T>
static inline cudaError_t cudaMallocHost(T** ptr, size_t size, unsigned int flags = 0) {
  return flags == 0 ? ::cudaMallocHost((void**)(void*)ptr, size) : ::cudaHostAlloc((void**)(void*)ptr, size, flags);
}

template <class T>
static inline cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags) {
  return ::cudaHostAlloc((void**)(void*)ptr, size, flags);
}

template <class T>
static inline cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal) {
  return ::cudaMallocManaged((void**)(void*)devPtr, size, flags);
}

template <class T>
static inline cudaError_t cudaMallocPitch(T** devPtr, size_t* pitch, size_t width, size_t height) {
  return ::cudaMallocPitch((void**)(void*)devPtr, pitch, width, height);
}

template <class T>
static inline cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaStream_t stream) {
  return ::cudaMallocAsync((void**)(void*)ptr, size, stream);
}

template <class T>
static inline cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return ::cudaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

template <class T>
static inline cudaError_t cudaMallocFromPoolAsync(T** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return ::cudaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

template <class T>
static inline cudaError_t cudaGetSymbolAddress(void** devPtr, const T& symbol) {
  return ::cudaGetSymbolAddress(devPtr, (const void*)&symbol);
}

template <class T>
static inline cudaError_t cudaGetSymbolSize(size_t* size, const T& symbol) {
  if (!size) return ::cudaGetSymbolSize(size, (const void*)&symbol);
  *size = sizeof(T);
  return cudaSuccess;
}

template <class T>
static inline cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                             enum cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyToSymbol(static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaMemcpyToSymbol(static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                                  enum cudaMemcpyKind kind = cudaMemcpyHostToDevice, cudaStream_t stream = 0) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyToSymbolAsync(static_cast<const void*>(nullptr), src, count, offset, kind, stream);
  }
  return ::cudaMemcpyToSymbolAsync(static_cast<const void*>(&symbol), src, count, offset, kind, stream);
}

template <class T>
static inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                               enum cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyFromSymbol(dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaMemcpyFromSymbol(dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                                    enum cudaMemcpyKind kind = cudaMemcpyDeviceToHost, cudaStream_t stream = 0) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyFromSymbolAsync(dst, static_cast<const void*>(nullptr), count, offset, kind, stream);
  }
  return ::cudaMemcpyFromSymbolAsync(dst, static_cast<const void*>(&symbol), count, offset, kind, stream);
}

template <class T>
static inline cudaError_t cudaGraphAddMemcpyNodeToSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                         const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                         const T& symbol, const void* src, size_t count, size_t offset,
                                                         enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphAddMemcpyNodeToSymbol(pGraphNode, graph, pDependencies, numDependencies, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphAddMemcpyNodeToSymbol(pGraphNode, graph, pDependencies, numDependencies, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphAddMemcpyNodeFromSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                           const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                           void* dst, const T& symbol, size_t count, size_t offset,
                                                           enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphAddMemcpyNodeFromSymbol(pGraphNode, graph, pDependencies, numDependencies, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphAddMemcpyNodeFromSymbol(pGraphNode, graph, pDependencies, numDependencies, dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphMemcpyNodeSetParamsToSymbol(cudaGraphNode_t node, const T& symbol, const void* src,
                                                               size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphMemcpyNodeSetParamsToSymbol(node, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphMemcpyNodeSetParamsToSymbol(node, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphMemcpyNodeSetParamsFromSymbol(cudaGraphNode_t node, void* dst, const T& symbol,
                                                                 size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphMemcpyNodeSetParamsFromSymbol(node, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphMemcpyNodeSetParamsFromSymbol(node, dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphExecMemcpyNodeSetParamsToSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                                   const T& symbol, const void* src, size_t count,
                                                                   size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphExecMemcpyNodeSetParamsFromSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                                     void* dst, const T& symbol, size_t count,
                                                                     size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphExecMemcpyNodeSetParamsFromSymbol(hGraphExec, node, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphExecMemcpyNodeSetParamsFromSymbol(hGraphExec, node, dst, static_cast<const void*>(&symbol), count, offset, kind);
}
#endif

// Arrays, texture objects and the functions that read them (texture_types.h, texture_indirect_functions.h).
#ifdef CUDA_EMU_ENABLE_TEXTURES
#include "channel_descriptor.h"
#include "texture_indirect_functions.h"
#endif

#endif

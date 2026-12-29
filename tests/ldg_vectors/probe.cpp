// Syntax only. Instantiate real calls, including the explicit-template spelling.
#include "cuda_builtins.h"

using V = VECTOR;
V probe(const V* p) {
#if EXPLICIT
  return __ldg<V>(p);
#else
  return __ldg(p);
#endif
}

uint3 index_probe() {
  return {blockIdx.x, threadIdx.y, threadIdx.z};
}

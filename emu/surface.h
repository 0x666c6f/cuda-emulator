#ifndef CUDA_EMULATOR_SURFACE_H
#define CUDA_EMULATOR_SURFACE_H

#include <stddef.h>
#include "surface_types.h"

namespace emu {

namespace surface {
// sured.b of PTX: one atomic add, min, max, and or or of the element at (x bytes, y, z) with operand, as on a GB10
// (tests/surface_reductions). bytes is 4 or 8 and equal to the element; add wraps, min and max compare as signed or
// unsigned, and the boundary mode applies as for a store: Zero drops it, Clamp reduces the edge element, Trap stops.
enum Reduction { kReduceAdd, kReduceMin, kReduceMax, kReduceAnd, kReduceOr };
void reduce(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode, Reduction op,
            bool is_signed, unsigned long long operand, size_t bytes);
}  // namespace surface

// Non-owning binding. Keep the packed bytes and the binding alive until all launches finish.
// Height and depth are one for unused axes. Depth counts layers or faces for arrays and cubes.
class Surface {
 public:
  Surface(int kind, void* data, size_t capacity, int element_bytes, int width, int height = 1, int depth = 1);
  ~Surface();
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  cudaSurfaceObject_t object() const { return id_; }

 private:
  cudaSurfaceObject_t id_;
};

namespace surface {
void transfer(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode,
              void* value, size_t bytes, bool write);
}  // namespace surface
}  // namespace emu

#endif

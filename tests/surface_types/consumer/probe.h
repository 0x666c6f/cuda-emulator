#include <type_traits>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
static_assert(CUDART_VERSION == 13050, "CUDA 13.5 required");
#else
#include "api.h"
#include "cuda_builtins.h"
#include <surface_indirect_functions.h>
#endif
static_assert(std::is_same_v<cudaSurfaceObject_t, unsigned long long>);
static_assert(std::is_enum_v<cudaSurfaceBoundaryMode>);
static_assert(cudaBoundaryModeZero == 0 && cudaBoundaryModeClamp == 1 && cudaBoundaryModeTrap == 2);
struct UserPixel { unsigned bits; };

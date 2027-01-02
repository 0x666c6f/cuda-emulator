// SPDX-License-Identifier: Apache-2.0
// The one table of surface objects. On a GB10 the runtime and the driver share them (gpuq gate 2709): an object from
// cudaCreateSurfaceObject is one of cuSurfObjectCreate and the other way round. The runtime's functions
// (surface_object_functions.h) and the driver's go through these. They give the error and record none: each API records
// or converts its own.
#ifndef CUDA_EMULATOR_SURFACE_OBJECTS_H
#define CUDA_EMULATOR_SURFACE_OBJECTS_H

#include "texture_types.h"  // cudaResourceDesc
#include "surface_types.h"

namespace emu {
namespace surface_objects {
/* An object over the CUDA array of the description. cudaErrorInvalidValue for no place, no description or another kind
 * of resource, cudaErrorInvalidResourceHandle for no array. An array without cudaArraySurfaceLoadStore gets an object
 * too, as on a GB10; a kernel that uses it stops. */
cudaError_t create(cudaSurfaceObject_t* object, const cudaResourceDesc* resource);
/* Success also for 0 and for a name that is not there, as on a GB10 */
cudaError_t destroy(cudaSurfaceObject_t object);
/* The description it was made from, with flags 0. cudaErrorInvalidDevice for no place (so a GB10), cudaErrorInvalidValue
 * for a name that is not there. */
cudaError_t resource(cudaResourceDesc* out, cudaSurfaceObject_t object);
}  // namespace surface_objects
}  // namespace emu

#endif

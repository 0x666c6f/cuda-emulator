/* surface_object_functions.h — the functions of the CUDA runtime for surface objects over CUDA arrays, for those of
 * surface_indirect_functions.h. cuda_runtime.h includes it with CUDA_EMU_ENABLE_TEXTURES.
 *
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef CUDA_EMULATOR_SURFACE_OBJECT_FUNCTIONS_H
#define CUDA_EMULATOR_SURFACE_OBJECT_FUNCTIONS_H

#include "cuda_runtime_api.h"
#include "surface_types.h"
#include "texture_types.h"

extern "C" {
extern cudaError_t CUDARTAPI cudaCreateSurfaceObject(cudaSurfaceObject_t* pSurfObject, const struct cudaResourceDesc* pResDesc);
extern cudaError_t CUDARTAPI cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject);
extern cudaError_t CUDARTAPI cudaGetSurfaceObjectResourceDesc(struct cudaResourceDesc* pResDesc, cudaSurfaceObject_t surfObject);
}
#endif

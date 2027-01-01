// SPDX-License-Identifier: Apache-2.0
// cudaArrayGetPlane as a GB10 answers it (tests/array_get_plane). A GB10 makes no planar array: cudaMallocArray and
// cudaMalloc3DArray refuse NV12 and the YUV kinds at every size and flag, and so does the driver. So every array has
// no plane to give: any plane index, a NULL output included, is cudaErrorInvalidValue and the output is not written.
// A NULL array is cudaErrorInvalidResourceHandle, checked first. A freed array is cudaErrorContextIsDestroyed (709)
// on a GB10; the emulator cannot tell a freed array yet, so that case is not claimed here.
#include "runtime_state.h"
#include "texture_types.h"

extern "C" cudaError_t cudaArrayGetPlane(cudaArray_t* pPlaneArray, cudaArray_t hArray, unsigned int planeIdx) {
  (void)pPlaneArray;
  (void)planeIdx;
  if (!hArray) return emu::rt::record_error(cudaErrorInvalidResourceHandle);
  return emu::rt::record_error(cudaErrorInvalidValue);
}

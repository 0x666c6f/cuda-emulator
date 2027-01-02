// arrays.cu on the emulator, with the public headers of an installed one. Its lines, or those of a fault:
//   replay level: cuArrayDestroy refuses a level of a mipmapped array, as cudaFreeArray does
//   replay flags: cuArray3DGetDescriptor gives no flags
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda.h>
#include "cuda_texture_objects.h" // the driver texture objects and arrays of the emulator; cuda.h includes it later (lane 6)
#include <cuda_runtime.h>

#include <string>

static std::string wrong;
static CUresult level_destroy(CUarray a) { return wrong == "level" ? CUDA_ERROR_INVALID_VALUE : cuArrayDestroy(a); }
static CUresult descriptor3d(CUDA_ARRAY3D_DESCRIPTOR* d, CUarray a) {
  const CUresult e = cuArray3DGetDescriptor_v2(d, a);
  if (wrong == "flags" && e == CUDA_SUCCESS) d->Flags = 0;
  return e;
}
#define LEVEL_DESTROY(a) level_destroy(a)
#undef cuArray3DGetDescriptor
#define cuArray3DGetDescriptor descriptor3d
#define main fixture_main
#include "arrays.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}

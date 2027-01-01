// channel.cu on the emulator. Its lines, or those of a fault:
//   replay null: a null array is cudaErrorInvalidValue, as a null desc is
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <last_error.h> // cudaGetLastError, which the installed C API does not export yet

#include <string>

static std::string wrong;
static cudaError_t get(cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  if (wrong == "null" && !array) return cudaGetChannelDesc(nullptr, array); // cudaErrorInvalidValue, and its last error
  return cudaGetChannelDesc(desc, array);
}
#define GET_CHANNEL_DESC get
#define main fixture_main
#include "channel.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}

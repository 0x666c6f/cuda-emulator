// SPDX-License-Identifier: Apache-2.0
// What nvcc -rdc=true puts into the object of second.cu for the host
#include "../stub.h"

extern "C" void __cudaRegisterLinkedBinary_second_cu(void (*)(void**), void*, void*, void (*)(void*));
static void second(int* out) { stub<&second>(out); }
int counter[2];
float scale;
static void register_second(void** h) {
  handle = h;
  kernel(second, "_Z6secondPi"), variable(counter, "counter"), variable(scale, "scale", true);
}
__attribute__((constructor)) static void register_all() { __cudaRegisterLinkedBinary_second_cu(register_second, nullptr, nullptr, nullptr); }
void run_second(int* out) {
  const float other = 2;
  cudaMemcpyToSymbol(scale, &other, 4);
  RUN(second, 1, 32)(out);
}

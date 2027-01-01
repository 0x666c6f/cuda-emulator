// SPDX-License-Identifier: Apache-2.0
// What nvcc -rdc=true puts into the object of first.cu for the host
#include "../stub.h"

extern "C" void __cudaRegisterLinkedBinary_first_cu(void (*)(void**), void*, void*, void (*)(void*));
static void first(int* out) { stub<&first>(out); }
struct Work {
  char kind;
  double value;
};
void third(int more, int* out, Work work) { stub<&third>(more, out, work); }
int step;
extern int counter[2];
static void* choices[2];
static void register_first(void** h) {
  handle = h;
  kernel(first, "_Z5firstPi"), kernel(third, "_Z5thirdiPi4Work"), variable(step, "step"), variable(choices, "__nv_static_25__444c5319_8_first_cu_step_choices");
}
__attribute__((constructor)) static void register_all() { __cudaRegisterLinkedBinary_first_cu(register_first, nullptr, nullptr, nullptr); }
#include "host.h"

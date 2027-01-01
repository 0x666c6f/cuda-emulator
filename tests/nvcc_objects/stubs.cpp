// SPDX-License-Identifier: Apache-2.0
// What nvcc puts into an object in place of the kernels of kernels.cu: functions of the host that launch, the variables under their names, and the calls that register both with the PTX.
// check.py puts kernels.ptx into nvcc's container. So a machine without nvcc runs the same program
#include "stub.h"

extern "C" const unsigned long long container[];

struct Pair {
  char kind;
  double value;
};
template <class T>
static void mix(T* out, int n, float a) { stub<&mix<T>>(out, n, a); }
static void tell(int* out, Pair p) { stub<&tell>(out, p); }
static void rooms(int* out) { stub<&rooms>(out); }
static void large(int* out) { stub<&large>(out); }
static void meet(int* place, int* out) { stub<&meet>(place, out); }
static void ranks(int* out) { stub<&ranks>(out); }
static int seen[4];
static float only_here[3];
static float weights[2];
static const char iter_swap = 0;  // as in the headers of CUDA: a constant, in memory that is only for reading
static int* total_place;
#define total (*total_place)

static struct {
  int magic, version;
  const unsigned long long* data;
  void* more;
} wrapper = {0x466243B1, 1, container, nullptr};
__attribute__((constructor)) static void register_all() {
  handle = __cudaRegisterFatBinary(&wrapper);
  kernel(mix<int>, "_Z3mixIiEvPT_if"), kernel(mix<float>, "_Z3mixIfEvPT_if"), kernel(ranks, "_Z5ranksPi"), kernel(meet, "_Z4meetPiS_"), kernel(large, "_Z5largePi"), kernel(rooms, "_Z5roomsPi");
  kernel(tell, "_Z4tellPi4Pair");
  variable(seen, "seen"), variable(only_here, "only_here"), variable(weights, "weights", true);
  __cudaRegisterManagedVar(handle, reinterpret_cast<void**>(&total_place), const_cast<char*>("total"), "total", 0, 4, 0, 0);
  variable(iter_swap, "_ZN37_INTERNAL_91b7b276_10_kernels_cu_seen4cuda3std3__45__cpo9iter_swapE");
  __cudaRegisterFatBinaryEnd(handle);
  atexit([] { __cudaUnregisterFatBinary(handle); });
  __cudaInitModule(handle);
}

#include "host.h"

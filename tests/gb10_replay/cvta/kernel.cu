// __cvta_generic_to_shared on `__shared__` variables and on the shared memory of the launch, in source for CUDA alone.
// Two kinds of answer that must not be mixed. offsets: the distance of two places of one object, which every machine has to give. bases: where an object starts, which only a device's layout says.
#include <stdint.h>

extern __shared__ unsigned char dynamic_bytes[];

struct Mixed { char tag; double value; short tail; };  // 24 bytes with holes
enum { BYTES, WORDS, DOUBLES, VECTORS, STRUCTS, DYNAMIC, OBJECTS };
enum { UP, DOWN, NARROW, POINTER, ALIGNED, COLUMNS };

#ifndef WRONG_THREAD
#define WRONG_THREAD -1  // a control: this thread takes the next element
#endif

// i: the element of the thread. n: the elements of the object.
template <class T>
__device__ __forceinline__ void look(const T* object, int i, int n, int which, int me, int threads, unsigned long long* offsets, unsigned long long* bases) {
  const T* p = object + (me == WRONG_THREAD ? i + 1 : i);
  const size_t at = __cvta_generic_to_shared(p), start = __cvta_generic_to_shared(object), end = __cvta_generic_to_shared(object + n);
  unsigned long long* o = offsets + size_t(which) * COLUMNS * threads + me;
  o[UP * threads] = at - start;
  o[DOWN * threads] = end - at;                                             // from the place behind the last element
  o[NARROW * threads] = (uint32_t)at - (uint32_t)start;                     // as kernels pass it to an instruction
  o[POINTER * threads] = (at - start) - (size_t)((const char*)p - (const char*)object);  // 0: the same distance as in generic addresses
  o[ALIGNED * threads] = at % alignof(T);                                   // 0: a load from shared memory asks for it
  if (threadIdx.x == 0) bases[blockIdx.x * OBJECTS + which] = start;
}

__global__ void with_variables(unsigned long long* offsets, unsigned long long* bases, int bytes) {
  __shared__ unsigned char some_bytes[77];
  __shared__ int words[33];
  __shared__ double doubles[19];
  __shared__ float4 vectors[11];
  __shared__ Mixed structs[7];
  const int threads = gridDim.x * blockDim.x, me = blockIdx.x * blockDim.x + threadIdx.x, k = threadIdx.x * 5 + blockIdx.x;
  look(some_bytes, k % 77, 77, BYTES, me, threads, offsets, bases);
  look(words, k % 33, 33, WORDS, me, threads, offsets, bases);
  look(doubles, k % 19, 19, DOUBLES, me, threads, offsets, bases);
  look(vectors, k % 11, 11, VECTORS, me, threads, offsets, bases);
  look(structs, k % 7, 7, STRUCTS, me, threads, offsets, bases);
  look(dynamic_bytes, k * 37 % bytes, bytes, DYNAMIC, me, threads, offsets, bases);
}
// The same launch memory without a variable of the kernel in front of it
__global__ void without_variables(unsigned long long* offsets, unsigned long long* bases, int bytes) {
  const int threads = gridDim.x * blockDim.x, me = blockIdx.x * blockDim.x + threadIdx.x, k = threadIdx.x * 5 + blockIdx.x;
  look(dynamic_bytes, k * 37 % bytes, bytes, DYNAMIC, me, threads, offsets, bases);
}

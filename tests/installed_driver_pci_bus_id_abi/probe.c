/* SPDX-License-Identifier: Apache-2.0
 * Compiled as C11 and as C++17, never run and never linked. check.py says what each part is for. */
#ifdef RUNTIME_FIRST
#include "cuda_runtime_api.h"
#include "cuda.h"
#else
#include "cuda.h"
#include "cuda_runtime_api.h"
#endif

#if defined(TYPES)
/* A pointer does not initialize an int: the message of the compiler names the type of the function. */
int type_get_by = &cuDeviceGetByPCIBusId;
int type_get = &cuDeviceGetPCIBusId;

#elif defined(VALUES)
/* The assembly has the name that the linker looks for, and the sizes. */
#ifdef __cplusplus
extern "C" {
#endif
void *link_get_by = (void *)&cuDeviceGetByPCIBusId;
void *link_get = (void *)&cuDeviceGetPCIBusId;
unsigned long size_result = sizeof(CUresult);
unsigned long size_device = sizeof(CUdevice);
#ifdef __cplusplus
}
#endif

#else
#ifdef __cplusplus
template <class A, class B> struct same { static const bool value = false; };
template <class A> struct same<A, A> { static const bool value = true; };
#define CHECK(function, type, label) static_assert(same<decltype(&function), type>::value, label)
#else
#define CHECK(function, type, label) _Static_assert(__builtin_types_compatible_p(__typeof__(&function), type), label)
#endif
#ifdef SWAPPED
typedef CUresult(CUDAAPI *GetBy)(const char *, CUdevice *);
typedef CUresult(CUDAAPI *Get)(CUdevice, int, char *);
#else
typedef CUresult(CUDAAPI *GetBy)(CUdevice *, const char *);
typedef CUresult(CUDAAPI *Get)(char *, int, CUdevice);
#endif
CHECK(cuDeviceGetByPCIBusId, GetBy, "signature of cuDeviceGetByPCIBusId");
CHECK(cuDeviceGetPCIBusId, Get, "signature of cuDeviceGetPCIBusId");
#endif

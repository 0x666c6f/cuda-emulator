/* API 1, name by name: a name that is gone, or has another type, does not compile. Every other name of emu/, in emu:: and
 * p1:: too, is internal. Run, it holds the library to this file's build. */
#include <type_traits>

#include "api.h"

#define HAS(name, ...) static_assert(std::is_same<decltype(&name), __VA_ARGS__>::value, #name)
#define GIVES(expression, ...) static_assert(std::is_same<decltype(expression), __VA_ARGS__>::value, #expression)

/* what a launcher's source names; nothing here can be called. It comes before
 * cuda_builtins.h, whose gridDim and blockDim are macros. */
GIVES(cudaLaunchConfig_t::gridDim, dim3);
GIVES(cudaLaunchConfig_t::blockDim, dim3);
GIVES(cudaLaunchConfig_t::dynamicSmemBytes, size_t);
GIVES(cudaLaunchConfig_t::stream, cudaStream_t);
GIVES(cudaLaunchConfig_t::attrs, cudaLaunchAttribute*);
GIVES(cudaLaunchConfig_t::numAttrs, unsigned);
GIVES(cudaLaunchAttribute::id, cudaLaunchAttributeID);
GIVES(cudaLaunchAttribute().val.programmaticStreamSerializationAllowed, int);
GIVES(cudaLaunchAttribute().val.priority, int);
static_assert(std::is_pointer<cudaEvent_t>::value, "cudaEvent_t");
static_assert(cudaLaunchAttributeProgrammaticStreamSerialization != cudaLaunchAttributePriority, "launch attributes");

#include "cuda_builtins.h"
#include "cuda_fp16.h"
#include "fdiv_rn.h"
#include "fsub_rn.h"
#include "mxf4_emu.h"
#include "ptx_traps.h"

thread_local int p1::emu_rounding = 0; /* part of the API: the caller defines it (docs/CUDA_SCOPE.md) */

#if !defined(asm) || !defined(volatile)
#error "ptx_traps.h does not stop inline PTX"
#endif

static_assert(CUDA_EMULATOR_API == 1, "a new API number needs its own list");
static_assert(CUDA_EMULATOR_ABI >= 1, "the ABI has a number");

/* the launch */
HAS(emu::run_grid, void (*)(dim3, dim3, size_t, std::function<void()>));
HAS(emu::shared_region, void (*)(void*, size_t));
HAS(emu::weights, void (*)(const void*, size_t));
HAS(emu::stop, void (*)(const char*));

/* instructions that a kernel's PTX wrappers map to */
HAS(emu::copy_async, void (*)(void*, const void*, uint32_t));
HAS(emu::copies_commit, void (*)());
HAS(emu::copies_wait<0>, void (*)());
HAS(emu::ldmatrix_x4, void (*)(uint32_t*, const void*));
HAS(emu::mma_fp16, void (*)(float*, const uint32_t*, const uint32_t*));
using Mxfp4 = void (*)(float*, const uint32_t*, const uint32_t*, uint32_t, uint32_t);
static_assert(std::is_same<decltype(&p1::mma_mxf4_fragments<0, 0, 0, 0>), Mxfp4>::value, "p1::mma_mxf4_fragments");

/* device names */
HAS(__fmul_rn, float (*)(float, float));
HAS(__fadd_rn, float (*)(float, float));
HAS(emu::div_rn, float (*)(float, float));
HAS(__fdiv_rn, float (*)(float, float));
HAS(emu::sub_rn, float (*)(float, float));
HAS(__fsub_rn, float (*)(float, float));
HAS(__fmaf_rn, float (*)(float, float, float));
HAS(__float2int_rn, int (*)(float));
HAS(__uint_as_float, float (*)(uint32_t));
HAS(__float_as_uint, uint32_t (*)(float));
HAS(__byte_perm, uint32_t (*)(uint32_t, uint32_t, uint32_t));
HAS(__popc, int (*)(uint32_t));
HAS(__ldg<uint32_t>, uint32_t (*)(const uint32_t*));
HAS(__ballot_sync, uint32_t (*)(uint32_t, bool));
HAS(__cvta_generic_to_shared, uint64_t (*)(const void*));
HAS(__float2half_rn, half (*)(float));
HAS(__half2float, float (*)(half));
HAS(__ushort_as_half, half (*)(uint16_t));
HAS(__half_as_ushort, uint16_t (*)(half));
GIVES(__shfl_xor_sync(0u, 1.0f, 1), float);
GIVES(__shfl_up_sync(0u, 1u, 1), uint32_t);
inline auto call_syncthreads() { return __syncthreads(); }
GIVES(call_syncthreads(), void);
inline auto call_syncwarp() { return __syncwarp(); }
inline auto call_syncwarp_mask() { return __syncwarp(0xffffffffu); }
GIVES(call_syncwarp(), void);
GIVES(call_syncwarp_mask(), void);
GIVES(threadIdx, uint3&);
GIVES(blockIdx, uint3&);
GIVES(gridDim, dim3&);
GIVES(blockDim, dim3&);
static_assert(std::is_same<decltype(static_cast<float (*)(float, float)>(min)), float (*)(float, float)>::value, "min");
static_assert(std::is_same<decltype(static_cast<float (*)(float, float)>(max)), float (*)(float, float)>::value, "max");
GIVES(min(uint32_t(1), uint64_t(1)), uint32_t);
GIVES(min(-1, 1u), uint32_t);
GIVES(min(int16_t(1), 1), int);
GIVES(min(-1L, 1UL), unsigned long);
/* a min that would convert first does not compile: min(-1.5f, 2.0) was 0 */
template <class A, class B, class = void> struct HasMin : std::false_type {};
template <class A, class B> struct HasMin<A, B, decltype(void(min(A(), B())))> : std::true_type {};
static_assert(HasMin<float, float>::value && HasMin<int, unsigned>::value && HasMin<uint32_t, uint64_t>::value, "min");
static_assert(!HasMin<float, double>::value && !HasMin<double, float>::value && !HasMin<float, int>::value && !HasMin<int, double>::value, "min of a float or a double and another type");
static_assert(!HasMin<int, long>::value && !HasMin<unsigned, long>::value && !HasMin<int, uint64_t>::value && !HasMin<uint64_t, uint32_t>::value, "min of whole numbers of two sizes");

/* types and qualifiers */
HAS(make_uint2, uint2 (*)(uint32_t, uint32_t));
HAS(make_float2, float2 (*)(float, float));
GIVES(uint2::y, uint32_t);
GIVES(uint3::z, uint32_t);
GIVES(uint4::w, uint32_t);
GIVES(float2::y, float);
GIVES(float4::w, float);
GIVES(dim3(1, 1, 1).z, uint32_t);
static_assert(alignof(uint4) == 16 && alignof(float4) == 16, "uint4, float4");
extern __shared__ uint32_t shared_words[];
__host__ __device__ __forceinline__ void both() {}
__global__ void __launch_bounds__(64) kernel() { both(); }
HAS(kernel, void (*)());

int main() {
  emu::require_build();
  volatile int one = 1, low = -1;
  volatile int8_t byte = -1;
  const bool good = min(int(low), 1u) == 1u && min(1u, int(low)) == 1u && min(int8_t(byte), int(one)) == -1 && min(long(low), 1ul) == 1ul && min(uint32_t(7), uint64_t(1) << 32) == 7u;
  return good ? 0 : 1;
}

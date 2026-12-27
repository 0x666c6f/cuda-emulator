#ifndef SPARKPLUG_CUDA_SIM_BUILTINS_H
#define SPARKPLUG_CUDA_SIM_BUILTINS_H

#include "cuda_emu.h"

/* ---- the names device code uses ------------------------------------------------------------------------------ */

#define threadIdx (emu::B.cur->tid)
#define blockIdx (emu::B.idx)
#define gridDim (emu::B.grid)
#define blockDim (emu::B.dims)
/* Each expansion has a variable of its own, and its address is the same for all threads. */
#define __syncthreads()        \
  ([] {                        \
    static char here;          \
    emu::block_sync(&here);    \
  }())
#define __syncwarp() ((void)emu::warp_op(emu::sync_warp, nullptr, 0))
#define __shfl_xor_sync(mask, v, o) emu::shuffle<0>((mask), (v), (uint32_t)(o))
#define __shfl_up_sync(mask, v, o) emu::shuffle<1>((mask), (v), (uint32_t)(o))
static inline uint32_t __ballot_sync(uint32_t mask, bool p) {
  if (mask != 0xFFFFFFFFu) emu::stop("a ballot over part of a warp");
  const uint32_t in = p;
  return emu::warp_op(emu::ballot_warp, &in, 1).out[0];
}

namespace emu {

/* 32-bit leading-zero count (`clz.b32` / K11 live masks); 0 gives 32 without UB.
 * Kept in `emu::` by default so translation units with a local `__clz` (such as
 * Sparkplug `k11_emu.cpp:23`) do not collide. Define `SPARKPLUG_EMU_ENABLE_CLZ`
 * before including `cuda_builtins.h` to opt into `uint32_t __clz(uint32_t)`. */
inline constexpr uint32_t clz(uint32_t v) noexcept {
  if (v == 0u) return 32u;
  uint32_t n = 0u;
  if ((v & 0xFFFF0000u) == 0u) {
    n += 16u;
    v <<= 16;
  }
  if ((v & 0xFF000000u) == 0u) {
    n += 8u;
    v <<= 8;
  }
  if ((v & 0xF0000000u) == 0u) {
    n += 4u;
    v <<= 4;
  }
  if ((v & 0xC0000000u) == 0u) {
    n += 2u;
    v <<= 2;
  }
  if ((v & 0x80000000u) == 0u) {
    n += 1u;
  }
  return n;
}

}  // namespace emu

// One fiber runs through the whole update. No warp rendezvous or device fence.
#ifdef SPARKPLUG_EMU_ATOMIC_ADD_U32
template <class T>
static uint32_t atomicAdd(uint32_t*, T) = delete;

static inline uint32_t atomicAdd(uint32_t* word, uint32_t increment) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicAdd outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicAdd needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicAdd outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicAdd to read-only weights");
  return __atomic_fetch_add(word, increment, __ATOMIC_RELAXED);
}
#endif

#ifdef SPARKPLUG_EMU_ATOMIC_OR_U32
template <class T>
static uint32_t atomicOr(uint32_t*, T) = delete;

static inline uint32_t atomicOr(uint32_t* word, uint32_t mask) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicOr outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicOr needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicOr outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicOr to read-only weights");
  return __atomic_fetch_or(word, mask, __ATOMIC_RELAXED);
}
#endif

#ifdef SPARKPLUG_EMU_ATOMIC_AND_U32
template <class T>
static uint32_t atomicAnd(uint32_t*, T) = delete;

static inline uint32_t atomicAnd(uint32_t* word, uint32_t mask) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicAnd outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicAnd needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicAnd outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicAnd to read-only weights");
  return __atomic_fetch_and(word, mask, __ATOMIC_RELAXED);
}
#endif

// Finite binary64 operands. Keep the two roundings distinct even in a multiply followed by an add.
#ifdef SPARKPLUG_EMU_ENABLE_DOUBLE_RN
namespace emu::double_rn {
static_assert(sizeof(double) == 8 && FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
              "binary64 required");
using Wide = unsigned __int128;
constexpr uint64_t sign = 1ull << 63;
constexpr uint64_t hidden = 1ull << 52;
constexpr uint64_t inf = 0x7ff0000000000000ull;

// Magnitude is mantissa * 2^scale. Subnormals use the smallest normal's scale.
struct Parts {
  uint64_t mantissa;
  int scale;
};

inline Parts unpack(uint64_t magnitude) {
  if (magnitude >= inf) stop("double RN requires finite operands");
  const int field = int(magnitude >> 52);
  return {(magnitude & (hidden - 1)) | (field ? hidden : 0), field ? field - 1075 : -1074};
}

// Round once, directly at the subnormal spacing if necessary. The exact integer has at most 107 bits.
inline double pack(uint64_t polarity, Wide value, int scale) {
  if (!value) return bits<double>(polarity);
  const uint64_t hi = uint64_t(value >> 64);
  const int top = hi ? 127 - __builtin_clzll(hi) : 63 - __builtin_clzll(uint64_t(value));
  int shift = top - 52;
  if (scale + shift < -1074) shift = -1074 - scale;
  if (shift >= 128) return bits<double>(polarity);

  Wide kept;
  if (shift > 0) {
    kept = value >> shift;
    const Wide tail = value - (kept << shift);
    const Wide half = Wide(1) << (shift - 1);
    if (tail > half || (tail == half && (kept & 1))) ++kept;
  } else {
    kept = value << -shift;
  }
  if (scale + shift > 971) return bits<double>(polarity | inf);
  // Including the hidden bit adds one to the biased exponent for normals and propagates a rounding carry.
  const uint64_t biased = uint64_t(scale + shift + 1074) << 52;
  return bits<double>(polarity | (biased + uint64_t(kept)));
}
}  // namespace emu::double_rn

static inline double __dmul_rn(double a, double b) {
  using namespace emu::double_rn;
  const uint64_t x = emu::bits<uint64_t>(a), y = emu::bits<uint64_t>(b);
  const Parts p = unpack(x & ~sign), q = unpack(y & ~sign);
  return pack((x ^ y) & sign, Wide(p.mantissa) * q.mantissa, p.scale + q.scale);
}

static inline double __dadd_rn(double a, double b) {
  using namespace emu::double_rn;
  uint64_t x = emu::bits<uint64_t>(a), y = emu::bits<uint64_t>(b);
  if ((x & ~sign) < (y & ~sign)) std::swap(x, y);
  const Parts p = unpack(x & ~sign), q = unpack(y & ~sign);
  if (!p.mantissa) return emu::bits<double>(x & y);  // Only -0 plus -0 gives -0.
  const int gap = p.scale - q.scale;
  // Beyond 54 places the smaller term is strictly below even the half-step just below a power of two.
  if (gap > 54) return emu::bits<double>(x);
  const Wide big = Wide(p.mantissa) << gap;
  const Wide sum = ((x ^ y) & sign) ? big - q.mantissa : big + q.mantissa;
  return pack(sum ? x & sign : 0, sum, q.scale);
}
#endif

#ifdef SPARKPLUG_EMU_ENABLE_CLZ
static inline constexpr uint32_t __clz(uint32_t v) noexcept { return emu::clz(v); }
#endif

// The integer's 32 bits as an FP32 value, not its value converted.
#ifdef SPARKPLUG_EMU_INT_AS_FLOAT
static inline float __int_as_float(int v) { return emu::bits<float>(v); }
#endif

#ifdef SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
static inline double __longlong_as_double(long long v) {
  static_assert(sizeof(long long) == 8 && sizeof(double) == 8 && FLT_RADIX == 2 &&
                DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
                "__longlong_as_double requires 64-bit long long and binary64");
  return emu::bits<double>(v);
}
#endif

// A device ends the kernel here and reports an error; the process stops instead.
#ifdef SPARKPLUG_EMU_TRAP
[[noreturn]] static inline void __trap() { emu::stop("the kernel called __trap"); }
#endif

#endif

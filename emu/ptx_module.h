// SPDX-License-Identifier: Apache-2.0
// What the C++ of tools/ptx_module.py needs: registers are their bits, and addresses are numbers as on the device, of 32 bits in shared memory. docs/PTX_MODULES.md. Outside API 1.
#ifndef CUDA_EMU_PTX_MODULE_H
#define CUDA_EMU_PTX_MODULE_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <limits>
#include <type_traits>

#include "nvcc.h"
#include "ptx_modules.h"
#include "cuda_bf16.h"
#include "half.h"

#include "ptx_inline.h"
#include "ptx_tensor.h"
#include "ptx_bulk.h"
#include "ptx_tile.h"
#include "ptx_wmma.h"
#include "ptx_surface.h"
#ifdef CUDA_EMU_ENABLE_TEXTURES
#include "ptx_texture.h"
#endif

namespace emu::ptx_module {
/* The address of a shared variable that lies so many bytes behind the start of the block's memory, and the way back to the host */
inline uint32_t shared_name(uint32_t offset) { return uint32_t(__cvta_generic_to_shared(B.sm + offset)); }
inline unsigned char* shared_place(uint64_t address, int64_t offset) {
  const uint32_t number = uint32_t(address + offset), at = number - uint32_t(uintptr_t(B.sm));
  if (at < B.sm_size && plain_shared) return B.sm + at;  // nearly always: the block's own memory, and no other that a number could mean
  return static_cast<unsigned char*>(from_shared(number));
}
inline unsigned char* place(uint64_t address, int64_t offset) { return reinterpret_cast<unsigned char*>(uintptr_t(address)) + offset; }
inline uint64_t generic(uint64_t address, bool shared) { return shared ? uint64_t(uintptr_t(from_shared(uint32_t(address)))) : address; }

using Wide = unsigned __int128;
template <class T>
T load(const unsigned char* at) {
  T v;
  if (uintptr_t(at) % sizeof v) stop("a load from an address that is not a multiple of its size");
  memcpy(&v, at, sizeof v);
  return v;
}
template <class T>
void store(unsigned char* at, T v) {
  if (uintptr_t(at) % sizeof v) stop("a store to an address that is not a multiple of its size");
  memcpy(at, &v, sizeof v);
}
/* A shift by the width or more gives 0, or the sign */
template <class T>
std::make_unsigned_t<T> left(T v, uint32_t by) { return by < 8 * sizeof v ? std::make_unsigned_t<T>(std::make_unsigned_t<T>(v) << by) : std::make_unsigned_t<T>(0); }
template <class T>
std::make_unsigned_t<T> right(T v, uint32_t by) {
  if (by < 8 * sizeof v) return std::make_unsigned_t<T>(v >> by);
  return v < 0 ? std::make_unsigned_t<T>(~std::make_unsigned_t<T>(0)) : std::make_unsigned_t<T>(0);
}
template <class T>
T high(T a, T b) {
  using Twice = std::conditional_t<std::is_signed_v<T>, __int128, Wide>;
  return T(Twice(a) * Twice(b) >> 8 * sizeof(T));
}
/* A GB10 gives all ones for a division by zero, and for its rest */
template <class T>
T quotient(T a, T b) { return !b ? T(-1) : std::is_signed_v<T> && b == T(-1) ? T(0 - std::make_unsigned_t<T>(a)) : T(a / b); }
template <class T>
T remainder(T a, T b) { return !b ? T(-1) : std::is_signed_v<T> && b == T(-1) ? T(0) : T(a % b); }
/* neg and abs: a NaN of FP32 becomes 7FFFFFFF, and one of FP64 quiet with its sign */
inline uint32_t sign(uint32_t v, bool turn) { return (v & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FFFFFFFu : turn ? v ^ 0x80000000u : v & 0x7FFFFFFFu; }
inline uint64_t sign(uint64_t v, bool turn) {
  const uint64_t high = 1ull << 63;
  return (v & ~high) > 0x7FF0000000000000u ? v | 0x0008000000000000u : turn ? v ^ high : v & ~high;
}
/* To the numbers of TF32: from the middle away from zero. A NaN loses its low bits, and one that has no others becomes an infinity */
inline uint32_t tf32(uint32_t v) { return (v + ((v & 0x7FFFFFFFu) > 0x7F800000u ? 0u : 0x1000u)) & ~0x1FFFu; }
/* The usual operations, rounded to the nearest number: by the host's own instruction, which gives the same bits. What it could give otherwise is a NaN, and with `Flush` a result beside the
 * smallest normal number, and these take the long way */
template <ptx::Arithmetic Op, bool Flush, class T>
inline auto rounded(T x, T y = 0, T z = 0) {
  using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  const auto small = [](T v) {
    if constexpr (Flush) return ptx::arithmetic_flush(v);
    else return v;
  };
  const T a = small(x), b = small(y), c = small(z);
  T v;
  if constexpr (Op == ptx::Arithmetic::add) v = a + b;
  else if constexpr (Op == ptx::Arithmetic::sub) v = a - b;
  else if constexpr (Op == ptx::Arithmetic::mul) v = a * b;
  else if constexpr (Op == ptx::Arithmetic::div) v = a / b;
  else if constexpr (Op == ptx::Arithmetic::rcp) v = T(1) / a;
  else if constexpr (Op == ptx::Arithmetic::sqrt) v = sizeof(T) == 4 ? T(__builtin_sqrtf(float(a))) : T(__builtin_sqrt(double(a)));
  else v = sizeof(T) == 4 ? T(__builtin_fmaf(float(a), float(b), float(c))) : T(__builtin_fma(double(a), double(b), double(c)));
  const Bits raw = bits<Bits>(v), size = Bits(raw << 1);
  if (__builtin_expect(v == v && (!Flush || !size || size > Bits(0x01000000u)), 1)) return raw;
  return bits<Bits>(ptx::arithmetic<Op, rounding::rn, Flush, false>("an operation of FP64 with two different NaNs", x, y, z));
}
inline float flushed(float v) { return (bits<uint32_t>(v) & 0x7F800000u) ? v : bits<float>(bits<uint32_t>(v) & 0x80000000u); }
/* To an integer of 8 or 16 bits: towards zero, what is too large becomes the nearest number that there is. A NaN becomes 0, and a NaN of FP64 the bit of the sign */
template <class To, class F>
To whole(F v) {
  if (v != v) return sizeof v == 8 ? To(1u << (8 * sizeof(To) - 1)) : To(0);
  if (v >= F(std::numeric_limits<To>::max())) return std::numeric_limits<To>::max();
  return v <= F(std::numeric_limits<To>::min()) ? std::numeric_limits<To>::min() : To(v);
}
template <uint16_t Infinity>
uint16_t sign_of_half(uint16_t v, bool turn) { return (v & 0x7FFF) > Infinity ? 0x7FFF : turn ? v ^ 0x8000 : v & 0x7FFF; }
/* Two halves of 16 bits at a time, or one */
template <class H, class... W>
uint16_t half_of(H (*op)(decltype(W(), H())...), W... w) { return bits<uint16_t>(op(of_word<H>(w)...)); }
template <class H, class... W>
uint32_t halves_of(H (*op)(decltype(W(), H())...), W... w) { return half_of<H>(op, uint16_t(w)...) | uint32_t(half_of<H>(op, uint16_t(w >> 16)...)) << 16; }
}  // namespace emu::ptx_module
#endif

// SPDX-License-Identifier: Apache-2.0
// The shuffles, matches and lane masks of cuda/warp, over a whole warp and over some of its lanes. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// Each case is run by one warp. Its lanes are in group A, in group B, which does something else at the same time, or in none. Every read that a case makes is of a lane in its own group:
// for others PTX has no answer. An answer is one number of 64 bits for each lane.
#pragma once
#include <cuda/ptx>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/cstring>
#include <cuda/std/type_traits>
#include <cuda/warp>

#define HD __host__ __device__ inline
#define HD_APART __host__ __device__ __attribute__((noinline)) inline  // nvcc takes many minutes where it puts these into each case
namespace cs = cuda::std;
namespace cd = cuda::device;
typedef uint64_t u64;
typedef uint32_t u32;

HD u64 mixed(u64 x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
HD u64 mix(u64 h, u64 v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 29);
}
struct Three { unsigned char v[3]; };
struct Twelve { u32 v[3]; };
struct Twenty { unsigned short v[10]; };
template <class T> HD T made(u64 seed) {
  // Now and then infinities, NaNs with a payload and zeros of both signs, which have to come through as they are.
  const u64 edge[4] = {0x7FF0000000000001ull, 0xFFF8000000012345ull, 0x8000000000000000ull, 0x7F800001FFC12345ull};
  u64 w[3];
  for (int k = 0; k < 3; ++k) w[k] = mixed(seed * 4 + k), w[k] = w[k] % 8 ? w[k] : edge[w[k] >> 8 & 3];
  T v;
  cs::memcpy(&v, w, sizeof v);
  return v;
}
template <class T> HD u64 hash(const T& v, bool pred) {
  u64 h = pred ? 3 : 5;
  unsigned char b[sizeof(T)];
  cs::memcpy(b, &v, sizeof v);
  for (unsigned char x : b) h = mix(h, x);
  return h;
}
constexpr u64 kNone = 0xA5A5A5A5A5A5A5A5ull;

enum Mode { UP, DOWN, XOR, IDX };
// The lane that lane i reads, by the text of PTX: only for making cases, which must not read a lane outside their group.
HD int source(int mode, int width, int i, int n) {
  const int first = i & ~(width - 1), last = first | (width - 1);
  const int j = mode == UP ? i - n : mode == DOWN ? i + n : mode == XOR ? i ^ n : first | (n & (width - 1));
  return j < first || j > last ? i : j;
}
HD_APART u32 lanes_of(u64 r, int kind) {
  switch (kind) {
    case 0: case 1: return 0xFFFFFFFFu;
    case 2: return u32(r) & u32(r >> 32);
    case 3: return u32(r);
    case 4: return 1u << (r % 32);
    case 5: return ~(1u << (r % 32));
    case 6: return r & 1 ? 0x55555555u : 0xAAAAAAAAu;
    default: return 0xFFFFFFFFu << (r % 32);
  }
}
struct Plan { u32 a, b; int n; };
HD_APART Plan plan(int mode, int width, u32 c) {
  const u64 r = mixed(0x100000000ull + c), s = mixed(r);
  Plan p;
  p.n = width == 1 ? 0 : mode == XOR ? 1 + int(s % (width - 1)) : int(s % width);
  p.a = lanes_of(r, int(s >> 8 & 7));
  if (mode != IDX)
    for (bool more = true; more;) {
      more = false;
      for (int i = 0; i < 32; ++i)
        if (p.a >> i & 1 && !(p.a >> source(mode, width, i, p.n) & 1)) p.a |= 1u << source(mode, width, i, p.n), more = true;
    }
  p.b = s >> 16 & 3 ? ~p.a : ~p.a & u32(s >> 32);  // and at times lanes in neither
  return p;
}
// One of the lanes of the mask in the segment of lane i, written as the libcu++ function takes it: any number that is the same modulo the width.
HD_APART int chosen(u32 mask, int width, int i, u64 r) {
  const int first = i & ~(width - 1);
  int count = 0;
  for (int j = first; j < first + width; ++j) count += mask >> j & 1;
  int left = int(r % u32(count)), j = first;
  for (;; ++j)
    if (mask >> j & 1 && left-- == 0) break;
  return (r >> 32 & 3) ? j - first : j + width * (int(r >> 40 & 15) - 8);
}

// The four ways to write a call. The last two have no mask, so they are only for a whole warp.
#define FORMS(f)                                                                      \
  switch (mask == 0xFFFFFFFFu ? form : form & 1) {                                     \
    case 0: { const auto r = cd::f<W>(v, n, mask); return hash(r.data, r.pred); }      \
    case 1: { const auto r = cd::f(v, n, mask, I()); return hash(r.data, r.pred); }    \
    case 2: { const auto r = cd::f(v, n, I()); return hash(r.data, r.pred); }          \
    default: { const auto r = cd::f<W>(v, n); const T t = r; return hash(t, r.pred); } \
  }
template <int M, int W, class T> __device__ u64 call(const T& v, int n, u32 mask, int form) {
  typedef cs::integral_constant<int, W> I;
  if constexpr (M == UP) FORMS(warp_shuffle_up)
  if constexpr (M == DOWN) FORMS(warp_shuffle_down)
  if constexpr (M == XOR) FORMS(warp_shuffle_xor)
  if constexpr (M == IDX) FORMS(warp_shuffle_idx)
}
template <int M, int W, class T> __device__ u64 shuffled(u32 c, int lane) {
  const Plan p = plan(M, W, c);
  const T v = made<T>(u64(c) << 8 | lane);
  const u64 r = mixed(u64(c) << 16 | lane);
  if (p.a >> lane & 1) return call<M, W>(v, M == IDX ? chosen(p.a, W, lane, r) : p.n, p.a, int(c >> 4 & 3));
  if (p.b >> lane & 1) return call<IDX, W>(v, chosen(p.b, W, lane, r), p.b, int(c >> 4 & 3));
  return kNone;
}
constexpr u32 kShuffles = 6144;
template <int M, class T> struct Shuffles {
  static constexpr u32 count = kShuffles;
  static __device__ u64 answer(u32 c, int lane) {
    switch (c % 6) {
      case 0: return shuffled<M, 1, T>(c, lane);
      case 1: return shuffled<M, 2, T>(c, lane);
      case 2: return shuffled<M, 4, T>(c, lane);
      case 3: return shuffled<M, 8, T>(c, lane);
      case 4: return shuffled<M, 16, T>(c, lane);
      default: return shuffled<M, 32, T>(c, lane);
    }
  }
};

// The instruction itself with every offset, clamp value and segment mask, also those that libcu++ never makes.
template <int M> __device__ u32 instruction(u32 v, bool& p, u32 offset, u32 clamp, u32 mask) {
  if constexpr (M == UP) return cuda::ptx::shfl_sync_up(v, p, offset, clamp, mask);
  if constexpr (M == DOWN) return cuda::ptx::shfl_sync_down(v, p, offset, clamp, mask);
  if constexpr (M == XOR) return cuda::ptx::shfl_sync_bfly(v, p, offset, clamp, mask);
  if constexpr (M == IDX) return cuda::ptx::shfl_sync_idx(v, p, offset, clamp, mask);
}
template <int M> struct Every {
  static constexpr u32 count = 32 * 32 * 32;
  static __device__ u64 answer(u32 c, int lane) {
    bool p;
    const u32 w = instruction<M>(u32(mixed(u64(c) << 8 | lane)), p, c & 31, (c >> 5 & 31) | (c >> 10) << 8, 0xFFFFFFFFu);
    return w | u64(p) << 32;
  }
};
// Bits of the offset above the fifth, which the instruction does not look at, and each lane with an index of its own. And the form without a predicate.
template <int M> struct High {
  static constexpr u32 count = 4096;
  static __device__ u64 answer(u32 c, int lane) {
    const u32 width = 1u << (c % 6), clamp = (M == UP ? 0 : width - 1) | (32 - width) << 8, r = u32(mixed(M == IDX ? u64(c) << 8 | lane : u64(c) << 8)), v = made<u32>(u64(c) << 8 | lane);
    bool p;
    const u32 w = instruction<M>(v, p, r, clamp, 0xFFFFFFFFu);
    return mix(w | u64(p) << 32, M == IDX ? cuda::ptx::shfl_sync_idx(int(v), r, clamp, 0xFFFFFFFFu) : cuda::ptx::shfl_sync_bfly(cs::bit_cast<float>(v), r & 31, 0x1Fu, 0xFFFFFFFFu) == 0.0f);
  }
};

// Matches: values from a few that differ in one word, in one bit or not at all, in two groups at the same time.
template <class T> HD T one_of(u32 c, int lane) {
  const u64 r = mixed(u64(c) << 8 | lane), first = mixed(c);
  u32 pick;
  switch (c / 8 % 5) {
    case 0: pick = 0; break;
    case 1: pick = lane == int(c / 40 % 32); break;
    case 2: pick = r % 2; break;
    case 3: pick = r % 4; break;
    default: pick = r % 8;
  }
  if constexpr (cs::is_same_v<T, bool>) {
    return (first ^ pick) & 1;
  } else {
    unsigned char b[sizeof(T)];
    for (size_t k = 0; k < sizeof(T); ++k) b[k] = (unsigned char)(mixed(first + k));
    b[(first >> 8) % sizeof(T)] ^= (unsigned char)(pick << (first >> 16 & 5));
    T v;
    cs::memcpy(&v, b, sizeof v);
    return v;
  }
}
template <bool ALL, class T> struct Matches {
  static constexpr u32 count = 4096;
  static __device__ u64 answer(u32 c, int lane) {
    const u64 r = mixed(0x200000000ull + c), s = mixed(r);
    const u32 a = lanes_of(r, int(c % 8)), b = s & 3 ? ~a : ~a & u32(s >> 32), mask = a >> lane & 1 ? a : b;
    if (!(mask >> lane & 1)) return kNone;
    const T v = one_of<T>(c, lane);
    // Group B asks the other question.
    if (ALL == bool(a >> lane & 1)) return mask == 0xFFFFFFFFu && c & 1 ? cd::warp_match_all(v) : cd::warp_match_all(v, cd::lane_mask(mask));
    return (mask == 0xFFFFFFFFu && c & 1 ? cd::warp_match_any(v) : cd::warp_match_any(v, cd::lane_mask{mask})).value() | u64(1) << 40;
  }
};

struct Masks {
  static constexpr u32 count = 256;
  static __device__ u64 answer(u32 c, int lane) {
    typedef cd::lane_mask M;
    const M x(u32(mixed(u64(c) << 8 | lane))), y{u32(mixed(c))};
    const int by = int(c % 32);
    M z = x;
    z &= y, z |= y << by, z ^= x >> by, z <<= by / 2, z >>= by / 3;
#ifdef CUDA_EMU_WARP_FAULT_WRONG_MASK
    z ^= M::this_lane();
#endif
    u64 h = mix(mix(mix(mix(1, z.value()), u32(~x & y)), (x | y).value()), (x ^ y).value());
    h = mix(mix(h, u64(M::this_lane().value()) | u64(M::all_less().value()) << 32), u64(M::all_less_equal().value()) | u64(M::all_greater().value()) << 32);
    h = mix(mix(h, u64(M::all_greater_equal().value()) | u64(M::all_not_equal().value()) << 32), u64(M::all().value()) | u64(M::none().value()) << 32);
    return mix(mix(h, u64(x == y) | u64(x != y) << 1 | u64(M() == M::none()) << 2), cuda::ptx::get_sreg_laneid());
  }
};
static_assert(cd::lane_mask(6).value() == 6 && (cd::lane_mask::all() & cd::lane_mask{5}) == cd::lane_mask(5) && u32(~cd::lane_mask()) == 0xFFFFFFFFu, "constant expressions");
static_assert(!cs::is_convertible_v<u32, cd::lane_mask> && !cs::is_convertible_v<cd::lane_mask, u32>, "only by name");
// CUDA's own types. A down or an up shuffle by a number with CUDA's default mask and width.
static_assert(cs::is_same_v<decltype(cd::warp_shuffle_down(1.5, 1)), cd::warp_shuffle_result<double>> && cs::is_same_v<decltype(cd::warp_shuffle_result<char>::pred), bool>, "result");
static_assert(cs::is_same_v<decltype(cd::warp_match_any(1u)), cd::lane_mask> && cs::is_same_v<decltype(cd::warp_match_all(1u)), bool>, "result");

typedef const void* Pointer;
typedef cs::array<u32, 5> Five;
#define TYPES(X, M, name) X(name##_char, Shuffles<M, char>) X(name##_uint, Shuffles<M, u32>) X(name##_double, Shuffles<M, double>) X(name##_pointer, Shuffles<M, Pointer>) \
  X(name##_3, Shuffles<M, Three>) X(name##_12, Shuffles<M, Twelve>) X(name##_20, Shuffles<M, Twenty>)
#define MATCHES(X, A, name) X(name##_bool, Matches<A, bool>) X(name##_char, Matches<A, unsigned char>) X(name##_int, Matches<A, int>) X(name##_u64, Matches<A, u64>) \
  X(name##_3, Matches<A, Three>) X(name##_array, Matches<A, Five>)

#define CASES(RUN)                                                                                                    \
  RUN(every_up, Every<UP>) RUN(every_down, Every<DOWN>) RUN(every_bfly, Every<XOR>) RUN(every_idx, Every<IDX>)        \
  RUN(high_up, High<UP>) RUN(high_down, High<DOWN>) RUN(high_bfly, High<XOR>) RUN(high_idx, High<IDX>)                \
  TYPES(RUN, UP, up) TYPES(RUN, DOWN, down) TYPES(RUN, XOR, xor) TYPES(RUN, IDX, idx)                                 \
  MATCHES(RUN, false, any) MATCHES(RUN, true, all) RUN(lane_mask, Masks)

// 64 threads are two warps, and a warp has case after case. Now and then the block meets, so that its warps do not drift apart for good.
constexpr u32 kBlocks = 64, kWarps = 2 * kBlocks;
template <class Case> __global__ void kernel(u64* out) {
  const u32 warp = blockIdx.x * 2 + threadIdx.x / 32, lane = threadIdx.x % 32;
  for (u32 c = warp; c < Case::count; c += kWarps) {
    out[c * 32 + lane] = Case::answer(c, int(lane));
    if (c / kWarps % 16 == 7) __syncthreads();
  }
}

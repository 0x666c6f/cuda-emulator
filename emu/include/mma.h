// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's mma.h: the warp matrix functions of the CUDA C++ Programming Guide, 5.4.11, with the fragments and the bits of a GB10
// (tests/wmma/README.md). Outside API 1. What CUDA leaves undefined stops: docs/CUDA_SCOPE.md.
#ifndef CUDA_EMU_MMA_H
#define CUDA_EMU_MMA_H

#include <type_traits>

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "../mma_sync.h"

namespace nvcuda {
namespace wmma {

struct row_major;
struct col_major;
struct matrix_a;
struct matrix_b;
struct accumulator;
enum layout_t { mem_row_major, mem_col_major };

namespace precision {
struct tf32;
}
namespace experimental {
namespace precision {
struct u4;
struct s4;
struct b1;
}
enum bmmaBitOp { bmmaBitOpXOR = 1, bmmaBitOpAND = 2 };
enum bmmaAccumulateOp { bmmaAccumulateOpPOPC = 1 };
}

// How a fragment stores its elements, and what fill_fragment takes for one.
template <typename T>
struct helper_traits {
  typedef T element_type, storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<precision::tf32> {
  typedef precision::tf32 element_type;
  typedef float storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::u4> {
  typedef experimental::precision::u4 element_type;
  typedef unsigned int storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::s4> {
  typedef experimental::precision::s4 element_type;
  typedef int storage_element_type, fill_argument_type;
};
template <>
struct helper_traits<experimental::precision::b1> {
  typedef experimental::precision::b1 element_type;
  typedef unsigned int storage_element_type, fill_argument_type;
};

}  // namespace wmma
}  // namespace nvcuda

namespace emu {
namespace wmma {

using mma::Form;
using mma::Type;

// The element types: what each is to the instructions, and how it stands in memory.
template <class T> struct Of { static constexpr Type type = Type::none; typedef T Memory; };
template <> struct Of<__half> { static constexpr Type type = Type::f16; typedef __half Memory; };
template <> struct Of<__nv_bfloat16> { static constexpr Type type = Type::bf16; typedef __nv_bfloat16 Memory; };
template <> struct Of<nvcuda::wmma::precision::tf32> { static constexpr Type type = Type::tf32; typedef float Memory; };
template <> struct Of<float> { static constexpr Type type = Type::f32; typedef float Memory; };
template <> struct Of<double> { static constexpr Type type = Type::f64; typedef double Memory; };
template <> struct Of<int> { static constexpr Type type = Type::s32; typedef int Memory; };
template <> struct Of<signed char> { static constexpr Type type = Type::s8; typedef signed char Memory; };
template <> struct Of<unsigned char> { static constexpr Type type = Type::u8; typedef unsigned char Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::u4> { static constexpr Type type = Type::u4; typedef nvcuda::wmma::experimental::precision::u4 Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::s4> { static constexpr Type type = Type::s4; typedef nvcuda::wmma::experimental::precision::s4 Memory; };
template <> struct Of<nvcuda::wmma::experimental::precision::b1> { static constexpr Type type = Type::b1; typedef nvcuda::wmma::experimental::precision::b1 Memory; };
template <class Use> constexpr char kUse = 0;
template <> constexpr char kUse<nvcuda::wmma::matrix_a> = 'a';
template <> constexpr char kUse<nvcuda::wmma::matrix_b> = 'b';
template <> constexpr char kUse<nvcuda::wmma::accumulator> = 'c';
template <class Layout> constexpr int kRows = -1;
template <> constexpr int kRows<nvcuda::wmma::row_major> = 1;
template <> constexpr int kRows<nvcuda::wmma::col_major> = 0;

// A matrix that a warp has in fragments. A and B have `lines`, rows of A or columns of B, with K elements each.
struct Tile {
  char use;
  int m, n, k;
  Type type;
  constexpr int bits() const { return Form().bits(type); }
  constexpr int lines() const { return use == 'a' ? m : n; }
  constexpr bool three() const { return k == 16 && ((m == 16 && n == 16) || (m == 32 && n == 8) || (m == 8 && n == 32)); }
  // How many elements a lane has, or 0 for a fragment that CUDA does not have. `rows` is -1 without a layout.
  constexpr int elements(int rows) const {
    if (use == 'c') {
      const bool has = three() ? type == Type::f16 || type == Type::f32 || type == Type::s32 : m == 16 && n == 16 && k == 8 ? type == Type::f32
                       : m == 8 && n == 8 && (k == 4 ? type == Type::f64 : (k == 32 || k == 128) && type == Type::s32);
      return has && rows < 0 ? m * n / 32 : 0;
    }
    if (rows < 0) return 0;
    switch (type) {
      case Type::f16: return three() ? 16 : 0;  // twice or four times the same where the matrix has less for a lane
      case Type::bf16: case Type::u8: case Type::s8: return three() ? lines() * k / 32 : 0;
      case Type::tf32: return m == 16 && n == 16 && k == 8 ? 4 : 0;
      case Type::f64: return m == 8 && n == 8 && k == 4 ? 1 : 0;
      case Type::u4: case Type::s4: return m == 8 && n == 8 && k == 32 && rows == (use == 'a') ? 8 : 0;
      case Type::b1: return m == 8 && n == 8 && k == 128 && rows == (use == 'a') ? 32 : 0;
      default: return 0;
    }
  }
  // And in how many words of storage.
  constexpr int stored(int rows) const { return bits() < 8 && use != 'c' ? elements(rows) * bits() / 32 : elements(rows); }
};
// Which element of the matrix a GB10 has as element i of the fragment of lane 4g + t.
struct Place {
  int row, column;
};
constexpr Place place(const Tile& tile, int lane, int i) {
  const int g = lane / 4, t = lane % 4;
  if (tile.use == 'c') {
    const int low = i % 2, high = i / 2;
    if (tile.m == 8 && tile.n == 8) return {g, 2 * t + i};
    if (tile.m == 32) return {g + 8 * high, 2 * t + low};
    if (tile.n == 32) return {2 * t + low, g + 8 * high};
    return {g + 8 * (high % 2), 2 * t + low + 8 * (high / 2)};
  }
  // Registers of `each` elements go through K in steps of four lanes. A tall tile has lines g and g + 8 in turn, then two more. The other has one after the other.
  const int each = tile.bits() == 64 ? 1 : 32 / tile.bits(), steps = tile.k / (4 * each), all = tile.lines(), word = i / each % (steps * (all / 8));
  const bool tall = all == 32 || (tile.use == 'a' && all == 16);
  const int line = g + (tall ? 8 * (word % 2) + 16 * (word / (2 * steps)) : 8 * (word / steps)), step = tall ? word / 2 % steps : word % steps;
  const int along = each * (4 * step + t) + i % each;
  return tile.use == 'a' ? Place{line, along} : Place{along, line};
}

// In the library: all lanes are here with the same address, stride and tile. What CUDA leaves undefined stops.
void meet_memory(const void* p, unsigned ldm, const Tile& tile, bool rows, bool store);

inline int lane() { return int(B.cur->tid.x % 32u); }
// Each lane reads and writes its own elements here, in the caller's code, where a race check sees them.
template <class Storage, class Memory>
inline void load(Storage* x, int storage, const Memory* p, unsigned ldm, const Tile& tile, bool rows) {
  meet_memory(p, ldm, tile, rows, false);
  const int l = lane(), packed = 8 * int(sizeof(Storage)) / tile.bits();
  for (int i = 0; i < storage; i++) {
    const Place at = place(tile, l, i * packed);
    const size_t index = rows ? size_t(at.row) * ldm + size_t(at.column) : size_t(at.column) * ldm + size_t(at.row);
    x[i] = reinterpret_cast<const Storage*>(p)[index / size_t(packed)];
  }
}
template <class T>
inline void store(T* p, const T* x, int count, unsigned ldm, const Tile& tile, bool rows) {
  meet_memory(p, ldm, tile, rows, true);
  const int l = lane();
  for (int i = 0; i < count; i++) {
    const Place at = place(tile, l, i);
    p[rows ? size_t(at.row) * ldm + size_t(at.column) : size_t(at.column) * ldm + size_t(at.row)] = x[i];
  }
}

// D = A B + C by the instructions that nvcc makes of it for a GB10. A shape of 16 x 16 or 32 x 8 is two of 16 x 8, and 8 x 32 is that with rows and columns in each
// other's place. An FP16 C under an FP32 D is widened, and an FP16 D over an FP32 C is rounded once more. tf32 takes K in two steps of four.
constexpr Form form(const Tile& a, Type sum, int k, bool saturate, bool exclusive) {
  Form f;
  f.refused = nullptr;
  f.m = uint16_t(a.m * a.n == 64 ? 8 : 16);
  f.n = 8;
  f.k = uint16_t(k);
  f.a = f.b = a.type;
  f.d = f.c = sum;
  f.saturate = saturate;
  f.exclusive = exclusive;
  return f;
}
template <Type SUM, class D, class A, class C>
inline void product(D* d, const A* a, const A* b, const C* c, const Tile& tile, bool saturate = false, bool exclusive = false) {
  const int k = tile.type == Type::tf32 ? 4 : tile.k;
  const Form f = form(tile, SUM, k, saturate, exclusive);
  const bool flipped = tile.n == 32, square = tile.m == 16;
  const uint32_t *tall = reinterpret_cast<const uint32_t*>(flipped ? b : a), *flat = reinterpret_cast<const uint32_t*>(flipped ? a : b);
  for (int half = 0; half < tile.m * tile.n / (8 * f.m); half++) {
    const uint32_t *x = tall + (square ? 0 : half * f.a_words()), *y = flat + (square ? half * f.b_words() * (tile.k / k) : 0);
    const int each = f.m * f.n / 32;  // elements of C and D
    alignas(8) uint32_t sum[8] = {}, *const words = sum;
    if constexpr (SUM == Type::f32 && sizeof(C) == 2) for (int i = 0; i < each; i++) sum[i] = bits<uint32_t>(__half2float(c[each * half + i]));
    else memcpy(sum, c + each * half, size_t(each) * sizeof(C));
    for (int step = 0; step < tile.k / k; step++) mma::sync(f, words, x + step * f.a_words(), y + step * f.b_words(), words);
    if constexpr (SUM == Type::f32 && sizeof(D) == 2) for (int i = 0; i < each; i++) d[each * half + i] = __float2half_rn(bits<float>(sum[i]));
    else memcpy(d + each * half, sum, size_t(each) * sizeof(D));
  }
}

}  // namespace wmma
}  // namespace emu

namespace nvcuda {
namespace wmma {

template <typename T, int size, int packed_size = size>
struct alignas(8) __frag_base {
  enum { num_elements = size };
  enum { num_storage_elements = packed_size };
  typedef T element_type;
  typedef typename helper_traits<T>::storage_element_type storage_element_type;
  storage_element_type x[num_storage_elements];
};
template <typename Use, int m, int n, int k, typename T, typename Layout = void>
class fragment : public __frag_base<T, emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.elements(emu::wmma::kRows<Layout>),
                                    emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.stored(emu::wmma::kRows<Layout>)> {
  static_assert(emu::wmma::Tile{emu::wmma::kUse<Use>, m, n, k, emu::wmma::Of<T>::type}.elements(emu::wmma::kRows<Layout>) != 0, "CUDA has no such fragment");
};

// The arguments that all lanes of a warp share must be the same in all.
template <int m, int n, int k, typename T, typename Layout>
static inline void load_matrix_sync(fragment<matrix_a, m, n, k, T, Layout>& a, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm) {
  emu::wmma::load(a.x, a.num_storage_elements, p, ldm, {'a', m, n, k, emu::wmma::Of<T>::type}, emu::wmma::kRows<Layout> == 1);
}
template <int m, int n, int k, typename T, typename Layout>
static inline void load_matrix_sync(fragment<matrix_b, m, n, k, T, Layout>& b, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm) {
  emu::wmma::load(b.x, b.num_storage_elements, p, ldm, {'b', m, n, k, emu::wmma::Of<T>::type}, emu::wmma::kRows<Layout> == 1);
}
template <int m, int n, int k, typename T>
static inline void load_matrix_sync(fragment<accumulator, m, n, k, T>& c, const typename emu::wmma::Of<T>::Memory* p, unsigned ldm, layout_t layout) {
  emu::wmma::load(c.x, c.num_storage_elements, p, ldm, {'c', m, n, k, emu::wmma::Of<T>::type}, layout == mem_row_major);
}
template <int m, int n, int k, typename T>
static inline void store_matrix_sync(typename emu::wmma::Of<T>::Memory* p, const fragment<accumulator, m, n, k, T>& d, unsigned ldm, layout_t layout) {
  emu::wmma::store(p, d.x, d.num_elements, ldm, {'c', m, n, k, emu::wmma::Of<T>::type}, layout == mem_row_major);
}

template <typename T, int size, int packed_size>
static inline void fill_fragment(__frag_base<T, size, packed_size>& f, const typename helper_traits<T>::fill_argument_type& in) {
  typename helper_traits<T>::storage_element_type v = in;
  if constexpr (size != packed_size) {  // elements of 4 bits or one
    const unsigned low = unsigned(in) & (size == 32 ? 1u : 15u);
    v = decltype(v)(low * (size == 32 ? 0xFFFFFFFFu : 0x11111111u));
  }
  for (int i = 0; i < packed_size; i++) f.x[i] = v;
}

// FP16 with any two of FP16 and FP32 for D and C.
template <int m, int n, int k, typename D, typename LayoutA, typename LayoutB, typename C>
static inline void mma_sync(fragment<accumulator, m, n, k, D>& d, const fragment<matrix_a, m, n, k, __half, LayoutA>& a, const fragment<matrix_b, m, n, k, __half, LayoutB>& b,
                            const fragment<accumulator, m, n, k, C>& c) {
  using namespace emu::wmma;
  static_assert(sizeof(D) + sizeof(C) <= 8 && Of<D>::type != Type::s32 && Of<C>::type != Type::s32, "a product of FP16 has FP16 or FP32 accumulators");
  product<sizeof(D) + sizeof(C) == 4 ? Type::f16 : Type::f32>(d.x, a.x, b.x, c.x, {'a', m, n, k, Type::f16});
}
// BF16, tf32 and FP64.
template <int m, int n, int k, typename T, typename LayoutA, typename LayoutB, typename C>
static inline typename std::enable_if<emu::wmma::Of<T>::type != emu::wmma::Type::f16 && emu::wmma::Of<C>::type != emu::wmma::Type::s32>::type mma_sync(
    fragment<accumulator, m, n, k, C>& d, const fragment<matrix_a, m, n, k, T, LayoutA>& a, const fragment<matrix_b, m, n, k, T, LayoutB>& b, const fragment<accumulator, m, n, k, C>& c) {
  using namespace emu::wmma;
  static_assert(Of<C>::type == (Of<T>::type == Type::f64 ? Type::f64 : Type::f32), "CUDA has no such accumulator for this product");
  product<Of<C>::type>(d.x, a.x, b.x, c.x, {'a', m, n, k, Of<T>::type});
}
// Integers of 8 and 4 bits. With satf a sum past an int is its nearest end, without it the low 32 bits.
template <int m, int n, int k, typename T, typename LayoutA, typename LayoutB>
static inline typename std::enable_if<(emu::wmma::Of<T>::type >= emu::wmma::Type::u8 && emu::wmma::Of<T>::type <= emu::wmma::Type::s4)>::type mma_sync(
    fragment<accumulator, m, n, k, int>& d, const fragment<matrix_a, m, n, k, T, LayoutA>& a, const fragment<matrix_b, m, n, k, T, LayoutB>& b, const fragment<accumulator, m, n, k, int>& c,
    bool satf = false) {
  using namespace emu::wmma;
  product<Type::s32>(d.x, a.x, b.x, c.x, {'a', m, n, k, Of<T>::type}, satf);
}
static inline void bmma_sync(fragment<accumulator, 8, 8, 128, int>& d, const fragment<matrix_a, 8, 8, 128, experimental::precision::b1, row_major>& a,
                             const fragment<matrix_b, 8, 8, 128, experimental::precision::b1, col_major>& b, const fragment<accumulator, 8, 8, 128, int>& c,
                             experimental::bmmaBitOp op = experimental::bmmaBitOpXOR, experimental::bmmaAccumulateOp = experimental::bmmaAccumulateOpPOPC) {
  using namespace emu::wmma;
  product<Type::s32>(d.x, a.x, b.x, c.x, {'a', 8, 8, 128, Type::b1}, false, op == experimental::bmmaBitOpXOR);
}

// To nearest, and from the middle away from zero. A NaN loses its low bits, as on a GB10: one that has no others becomes an infinity.
static inline float __float_to_tf32(float in) {
  const uint32_t x = emu::bits<uint32_t>(in);
  return emu::bits<float>((x + ((x & 0x7FFFFFFFu) > 0x7F800000u ? 0u : 0x1000u)) & ~0x1FFFu);
}

}  // namespace wmma
}  // namespace nvcuda

#endif

// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for wmma.load, wmma.store and wmma.mma of PTX, over the matrices of wmma_tile.h. Not for use by hand.
#ifndef CUDA_EMU_PTX_WMMA_H
#define CUDA_EMU_PTX_WMMA_H

#include "ptx_bulk.h"
#include "wmma_tile.h"

namespace emu::ptx::wmma {
using ::emu::wmma::Tile;
using mma::Form;
using mma::Type;

// PTX moves FP32 accumulators of 8 x 8 too, which no product has. They lie where the integers do.
constexpr Tile tile(char use, int m, int n, int k, Type type) { return {use, m, n, k, use == 'c' && m * n == 64 && type == Type::f32 ? Type::s32 : type}; }
constexpr int registers(const Tile& t, bool rows) { return t.elements(t.use == 'c' ? -1 : rows) * t.bits() / (t.bits() == 64 ? 64 : 32); }
// The elements that lie side by side: without a stride, the next line comes after them.
constexpr uint32_t line(const Tile& t, bool rows) { return uint32_t(t.use == 'a' ? (rows ? t.k : t.m) : t.use == 'b' ? (rows ? t.n : t.k) : rows ? t.n : t.m); }
constexpr uint32_t lines(const Tile& t, bool rows) { return line(t, !rows); }

template <int Bits> struct Element { typedef uint32_t type; };  // elements of 4 bits and one come and go in words
template <> struct Element<64> { typedef uint64_t type; };
template <> struct Element<16> { typedef uint16_t type; };
template <> struct Element<8> { typedef uint8_t type; };

// Shared memory by 32 bits, checked from the first to the last element, or a generic address.
inline uint8_t* memory(uint32_t address, const Tile& t, bool rows, uint32_t stride) {
  const uint64_t elements = uint64_t(lines(t, rows) - 1) * stride + line(t, rows), bytes = elements * uint64_t(t.bits()) / 8;
  if (bytes > 101376u) stop("wmma.load or wmma.store outside the block's shared memory");  // more than any block has
  return bulk::place<bulk::Space::cta>(address, size_t(bytes));
}
inline uint8_t* memory(uint64_t address, const Tile&, bool, uint32_t) { return reinterpret_cast<uint8_t*>(uintptr_t(address)); }

template <char Use, int M, int N, int K, Type Of, bool Rows, class W, size_t R, class A>
inline void load(W (&r)[R], A address, uint32_t stride = line(tile(Use, M, N, K, Of), Rows)) {
  constexpr Tile t = tile(Use, M, N, K, Of);
  static_assert(registers(t, Rows) == int(R), "wmma.load: wrong number of registers, or a matrix that a GB10 does not load");
  typedef typename Element<t.bits()>::type E;
  E x[sizeof r / sizeof(E)];
  ::emu::wmma::load(x, int(sizeof r / sizeof(E)), reinterpret_cast<const E*>(memory(address, t, Rows, stride)), stride, t, Rows, sizeof r);
  memcpy(r, x, sizeof r);
}
template <int M, int N, int K, Type Of, bool Rows, class W, size_t R, class A>
inline void store(A address, const W (&r)[R], uint32_t stride = line(tile('c', M, N, K, Of), Rows)) {
  constexpr Tile t = tile('c', M, N, K, Of);
  static_assert(registers(t, Rows) == int(R), "wmma.store: wrong number of registers, or a matrix that a GB10 does not store");
  typedef typename Element<t.bits()>::type E;
  E x[sizeof r / sizeof(E)];
  memcpy(x, r, sizeof r);
  ::emu::wmma::store(reinterpret_cast<E*>(memory(address, t, Rows, stride)), x, int(sizeof r / sizeof(E)), stride, t, Rows, sizeof r);
}
template <int M, int N, int K, Type D, Type T, Type C, bool RowsA, bool RowsB, class W, size_t WD, size_t WA, size_t WB, size_t WC>
inline void product(W (&d)[WD], const W (&a)[WA], const W (&b)[WB], const W (&c)[WC], bool saturate, bool exclusive, Form::Round round) {
  static_assert(registers(tile('c', M, N, K, D), true) == int(WD) && registers(tile('a', M, N, K, T), RowsA) == int(WA) && registers(tile('b', M, N, K, T), RowsB) == int(WB) &&
                registers(tile('c', M, N, K, C), true) == int(WC), "wmma.mma: wrong number of registers, or a product that a GB10 does not have");
  typedef typename std::conditional<D == Type::f16, uint16_t, W>::type To;
  typedef typename std::conditional<C == Type::f16, uint16_t, W>::type From;
  To sum[sizeof d / sizeof(To)];
  From more[sizeof c / sizeof(From)];
  memcpy(more, c, sizeof c);
  ::emu::wmma::product<D == C ? D : Type::f32>(sum, a, b, more, {'a', M, N, K, T}, saturate, exclusive, round);
  memcpy(d, sum, sizeof d);
}

}  // namespace emu::ptx::wmma

#endif

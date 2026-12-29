// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for tiles of tensors: cp.async.bulk.tensor, cp.reduce.async.bulk.tensor and tensormap. Not for use by hand. docs/PTX_BULK.md has the rules.
#ifndef CUDA_EMU_PTX_TILE_H
#define CUDA_EMU_PTX_TILE_H

#include <algorithm>
#include <vector>

#include "ptx_bulk.h"

namespace emu::ptx::bulk::tensor {

/* ---- the descriptor, as cuTensorMapEncodeTiled of runtime_core.cpp writes it. It is not the one of a device ---- */

constexpr uint64_t kTiled = 0x544D4150;  // the upper half of word 1. Its lower half: type, rank, interleave, swizzle, two more fields, the fill, and bit 30 for im2col
enum Word { kAddress = 0, kFields = 1, kDim = 2, kStride = 7, kBox = 11, kStep = 13 };
enum Field { kType = 0, kRank = 8, kInterleave = 12, kSwizzle = 16, kFill = 24, kAlloc = 28 };  // the lowest bit of each
enum Type { u8, u16, u32, s32, u64, s64, f16, f32, f64, bf16, f32_ftz, tf32, tf32_ftz, b4x16, b4x16_p64, b6x16_p32, kTypes };  // the last one is b6p2x16 out of shared memory

struct Map {
  uint64_t base, dim[5], stride[5];  // stride[0] is that of one step in dimension 0, in bytes
  uint32_t type, rank, interleave, swizzle, box[5], step[5];
  uint32_t per = 1;    // elements in stride[0]: a map of b4x16 counts bytes here
  uint32_t data = 16;  // bytes in global memory for 16 in shared memory: 8 and 12 for the types with padding, which count the 16 elements of a group in bytes of shared memory
  bool fill;
};

/* A parameter is on the stack of the lane here, where the compiler of the host does not keep an alignment of 64. */
inline uint64_t* descriptor(uint8_t* p) {
  if (uintptr_t(p) % 64u && !in_local(p)) stop("a tensor map at an address that is not a multiple of 64");
  return reinterpret_cast<uint64_t*>(p);
}
inline uint8_t* outside(uint64_t address, bool write) {
  running_lane();
  if (!address) stop("a tensor map at a null address");
  if (touches(address, 128, B.sm, B.sm_cap)) stop("a tensor map in shared memory: a copy takes it from global or constant memory or a parameter alone");
  if (!Region::can_access(address, 128, write)) stop("a tensor map: address binding");
  return reinterpret_cast<uint8_t*>(uintptr_t(address));
}
inline void tiled(const uint64_t* d) {
  if (d[kFields] >> 32 != kTiled) stop("no tensor map: cuTensorMapEncodeTiled has not made it");
  if (d[kFields] >> 30 & 1u) stop("a tensor map of cuTensorMapEncodeIm2col: an sm_121 has no im2col");
}

inline Map read(uint64_t address, uint32_t rank) {
  const uint64_t* const d = descriptor(outside(address, false));
  tiled(d);
  const auto field = [&](Field f, uint32_t mask) { return uint32_t(d[kFields] >> f) & mask; };
  Map m = {};
  m.base = d[kAddress], m.type = field(kType, 0xFF), m.rank = field(kRank, 0xF), m.interleave = field(kInterleave, 0xF), m.swizzle = field(kSwizzle, 0xF), m.fill = field(kFill, 0xF);
  if (m.rank != rank) stop("a tensor map of another rank than the instruction");
  if (m.type >= kTypes) stop("a tensor map of a type that is not there");
  static constexpr uint8_t sizes[kTypes] = {1, 2, 4, 4, 8, 8, 2, 4, 8, 2, 4, 4, 4, 1, 1, 1};
  for (uint32_t i = 0; i < 5; ++i) {
    // A dimension that a larger rank has brought in has 0 in each field: a GB10 takes 1.
    const auto at_least_1 = [i, rank](uint64_t v) { return i < rank && v ? v : 1; };
    m.dim[i] = at_least_1(d[kDim + i]);
    m.stride[i] = i && i < rank ? d[kStride + i - 1] : 0;
    m.box[i] = uint32_t(at_least_1(d[kBox + i / 4] >> i % 4 * 16 & 0xFFFFu));
    m.step[i] = uint32_t(at_least_1(d[kStep] >> i * 8 & 0xFFu));
    if (m.box[i] > 256 || m.step[i] > 8) stop("a tensor map with a box or a step that is out of range");
  }
  m.stride[0] = m.interleave ? 8u << m.interleave : sizes[m.type];
  if (m.interleave > 2 || m.swizzle > 6) stop("a tensor map with an interleave or a swizzle that is not there");
  if (m.interleave && rank < 3) stop("a tensor map with an interleave needs three dimensions");
  if (m.interleave == 1 && m.swizzle) stop("a tensor map with CU_TENSOR_MAP_INTERLEAVE_16B and a swizzle: a GB10 stops at it");
  if (m.interleave == 2 && m.swizzle != 1) stop("a tensor map with CU_TENSOR_MAP_INTERLEAVE_32B and not CU_TENSOR_MAP_SWIZZLE_32B: a GB10 stops at it");
  if (!m.base || m.base % (m.interleave == 2 ? 32 : 16)) stop("a tensor map: a global address that is null or not aligned");
  if (m.fill && (m.type < f16 || m.type >= b4x16)) stop("a tensor map that fills whole numbers with a NaN");
  if (m.type == b4x16 && !m.interleave) {
    if (m.dim[0] % 2 || m.box[0] % 32) stop("a tensor map of 16U4 with an odd number of elements, or a box whose rows are no multiple of 16 bytes");
    m.dim[0] /= 2, m.box[0] /= 2, m.per = 2;
  }
  if (m.type > b4x16) {
    m.data = m.type == b4x16_p64 ? 8 : 12;
    if (m.interleave) stop("a tensor map of a packed type with padding and an interleave: a GB10 stops at it");
    if (m.box[0] != 128 || m.dim[0] % 128) stop("a tensor map of a packed type with padding: 128 elements in dimension 0 of the box, and a multiple of them in the tensor");
    bool aligned_ = m.base % 32 == 0;
    for (uint32_t i = 1; i < rank; ++i) aligned_ &= m.stride[i] % 32 == 0;
    if (!aligned_) stop("a tensor map of a packed type with padding: a global address or a stride that is no multiple of 32");
    if (m.swizzle == 1 || m.swizzle == 2 || m.swizzle == 5) stop("a tensor map of a packed type with padding and a swizzle that it does not have");
  }
  return m;
}
/* One for a copy into shared memory. */
inline Map read_in(uint64_t address, uint32_t rank) {
  const Map m = read(address, rank);
  if (m.swizzle == 6) stop("a tile into shared memory with CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B: a GB10 stops at it");
  return m;
}

/* ---- the tile: rows in shared memory, one behind the other ---- */

constexpr uint32_t element(uint32_t type) { return type == u8 ? 1 : type == u16 || type == f16 || type == bf16 ? 2 : type == u64 || type == s64 || type == f64 ? 8 : 4; }

struct Tile {
  Map m;
  int32_t at[5];
  uint32_t count[5], order[5], width, pitch, rows, offset;  // offset is that of the tile in its block's shared memory

  Tile(const Map& map, const int32_t (&start)[5], const uint8_t* shared) : m(map), order{0, 1, 2, 3, 4} {
    for (uint32_t i = 0; i < 5; ++i) at[i] = i < m.rank ? start[i] : 0, count[i] = (m.box[i] + m.step[i] - 1) / m.step[i];
    if (m.interleave) {  // a slice stands in dimension 0, and of the one before the last there is a single one
      count[m.rank - 2] = 1;
      order[m.rank - 2] = m.rank - 1, order[m.rank - 1] = m.rank - 2;
    } else {
      count[0] = m.box[0], m.step[0] = 1;
      if (m.box[0] * m.stride[0] % 16u) stop("a tensor map with a box whose rows are no multiple of 16 bytes");
      first();
    }
    shape(shared);
  }
  /* Four rows of their own places. */
  Tile(const Map& map, const int32_t (&start)[5], const uint8_t* shared, int) : m(map), order{0, 1, 2, 3, 4} {
    if (m.box[1] != 1) stop("tile::gather4 with a tensor map whose box has more than one row");
    for (uint32_t i = 0; i < 5; ++i) at[i] = start[i], count[i] = 1;
    count[0] = m.box[0], m.step[0] = 1;
    if (m.box[0] * m.stride[0] % 16u) stop("a tensor map with a box whose rows are no multiple of 16 bytes");
    first();
    count[1] = 4, gathers = true;
    shape(shared);
  }
  uint32_t bytes() const { return width * rows; }  // in shared memory, with the padding of a packed type
  uint32_t sent() const { return bytes() / 16u * m.data; }
  uint32_t extent() const { return pitch * (rows - 1) + (m.swizzle && !m.interleave ? pitch : width); }

  /* A row of the tile: where it stands in global memory if dimension 0 were at 0, and whether it is outside of the tensor or before its start. */
  struct Row {
    uint64_t from;
    bool out, before;
  };
  Row row(uint32_t line) const {
    Row r = {m.base, false, false};
    for (uint32_t i = 1; i < 5; ++i) {
      const uint32_t o = order[i], k = line % count[o];
      line /= count[o];
      const int64_t place = gathers && o == 1 ? int64_t(at[1 + k]) : gathers ? 0 : int64_t(at[o]) + int64_t(k) * m.step[o];
      r.before |= place < 0;
      r.out |= place < 0 || uint64_t(place) >= m.dim[o];
      r.from += uint64_t(place) * m.stride[o];
    }
    return r;
  }
  int64_t column(uint32_t j) const { return int64_t(at[0]) + int64_t(j) * m.step[0]; }
  /* Of the 8 bytes at a place of the tile. The bits 7 to 9 of the address in shared memory turn some of the lower ones. */
  uint32_t place(uint32_t line, uint32_t x) const {
    const uint32_t p = offset + line * pitch + x;
    const auto turn = [p](uint32_t from, uint32_t to) { return (p >> from & 1u) << to; };
    switch (m.swizzle) {
      case 1: return (p ^ turn(7, 4)) - offset;
      case 2: return (p ^ turn(7, 4) ^ turn(8, 5)) - offset;
      case 3: return (p ^ turn(7, 4) ^ turn(8, 5) ^ turn(9, 6)) - offset;
      case 4: return (p ^ turn(7, 5) ^ turn(8, 6)) - offset;
      case 5: return (p ^ turn(7, 5) ^ turn(8, 6) ^ turn(7, 3)) - offset;
      case 6: return (p ^ turn(7, 6)) - offset;
      default: return p - offset;
    }
  }
  /* The parts of shared memory that the tile has, in rising order. */
  std::vector<engine::Piece> pieces() const {
    std::vector<engine::Piece> all;
    if (width == pitch && m.data == 16) return {{0, extent()}};
    for (uint32_t line = 0; line < rows; ++line)
      for (uint32_t x = 0; x < width; x += 16) all.push_back({place(line, x) & ~15u, m.data});
    std::sort(all.begin(), all.end(), [](const engine::Piece& a, const engine::Piece& b) { return a.at < b.at; });
    size_t n = 0;
    for (const engine::Piece& p : all)
      if (n && all[n - 1].at + all[n - 1].bytes == p.at) all[n - 1].bytes += p.bytes;
      else all[n++] = p;
    all.resize(n);
    return all;
  }
  /* Each part of global memory that the tile reads, or writes: check(address, bytes). */
  template <class Check>
  void parts(bool write, Check check) const {
    const uint64_t unit = m.stride[0];
    for (uint32_t line = 0; line < rows; ++line) {
      const Row r = row(line);
      if (r.out) continue;
      if (m.interleave) {
        for (uint32_t j = 0; j < count[0]; ++j)
          if (column(j) >= 0 && uint64_t(column(j)) < m.dim[0]) check(r.from + uint64_t(column(j)) * unit, uint32_t(unit));
        continue;
      }
      const int64_t end = int64_t(m.dim[0] * unit + (write ? 15 : 0)) & (write ? ~15ll : ~0ll), first = std::max<int64_t>(0, at[0] * int64_t(unit)), last = std::min(end, at[0] * int64_t(unit) + int64_t(width));
      if (first < last) check(r.from + uint64_t(first) / 16 * m.data + uint64_t(first) % 16, uint32_t(last - first) / 16 * m.data + uint32_t(last - first) % 16);
    }
  }

 private:
  bool gathers = false;
  void first() {
    if (int64_t(at[0]) * int64_t(m.stride[0]) % int64_t(16 * m.per)) stop("a tile that starts at a place in dimension 0 that is no multiple of 16 bytes");
    if (m.data < 16 && at[0] % 128) stop("a tile of a packed type with padding that starts at a place in dimension 0 that is no multiple of 128");
    at[0] /= int32_t(m.per);
  }
  void shape(const uint8_t* shared) {
    width = count[0] * uint32_t(m.stride[0]);
    pitch = m.interleave || !m.swizzle ? width : m.swizzle == 1 ? 32 : m.swizzle == 2 ? 64 : 128;
    if (width > pitch) stop("a tensor map with a box whose rows are longer than its swizzle");
    rows = count[1] * count[2] * count[3] * count[4];
    offset = engine::offset_of(shared);
    if (offset % 128u) stop("a tile at a shared address that is not a multiple of 128");
  }
};

/* TF32 has 10 bits behind the point: the nearest one, or the even one of two. */
inline uint32_t to_tf32(uint32_t v) {
  if ((v & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFE000u;
  const uint32_t low = v & 0x1FFFu, high = v & ~0x1FFFu;
  return low > 0x1000u || (low == 0x1000u && (high & 0x2000u)) ? high + 0x2000u : high;
}

/* Groups of 16 elements: 8 or 12 bytes in global memory, then padding in shared memory, which stays as it is. */
inline void bring_packed(const Tile& t, uint8_t* target, uint32_t from, uint32_t to) {
  for (uint32_t group = from / t.m.data; group < to / t.m.data; ++group) {
    const uint32_t line = group / 8, x = group % 8 * 16;
    const Tile::Row r = t.row(line);
    const int64_t column = t.column(x);
    if (r.out || column < 0 || uint64_t(column) >= t.m.dim[0]) memset(target + t.place(line, x), 0, t.m.data);
    else memcpy(target + t.place(line, x), reinterpret_cast<const void*>(uintptr_t(r.from + uint64_t(column) / 16 * t.m.data)), t.m.data);
  }
}
/* The bytes from … to − 1 of a tile, a multiple of 16, into shared memory. */
inline void bring(const Tile& t, uint8_t* target, uint32_t from, uint32_t to) {
  if (t.m.data < 16) return bring_packed(t, target, from, to);
  const uint32_t unit = uint32_t(t.m.stride[0]), size = std::min(unit, 16u);
  for (uint32_t b = from; b < to; b += 16) {
    const uint32_t line = b / t.width, x = b % t.width;
    const Tile::Row r = t.row(line);
    uint8_t chunk[16];
    for (uint32_t i = 0; i < 16; i += size) {
      const int64_t column = t.column((x + i) / unit);
      if (!r.out && column >= 0 && uint64_t(column) < t.m.dim[0]) memcpy(chunk + i, reinterpret_cast<const void*>(uintptr_t(r.from + uint64_t(column) * unit + (x + i) % unit)), size);
      else for (uint32_t j = i; j < i + size; ++j) chunk[j] = !t.m.fill ? 0 : j % 2 ? 0x7F : 0xF7;
      if (!(!r.out && column >= 0 && uint64_t(column) < t.m.dim[0]) || (t.m.type != tf32 && t.m.type != tf32_ftz)) continue;
      for (uint32_t j = i; j < i + size; j += 4) {
        uint32_t v;
        memcpy(&v, chunk + j, 4);
        v = to_tf32(v);
        memcpy(chunk + j, &v, 4);
      }
    }
    for (uint32_t half = 0; half < 16; half += 8) memcpy(target + t.place(line, x + half), chunk + half, 8);
  }
}
inline void check_global(const Tile& t, bool write) {
  t.parts(write, [write](uint64_t address, uint32_t bytes) {
    if (!Region::can_access(address, bytes, write)) stop("a tile of a tensor: address binding");
    if (touches(address, bytes, B.sm, B.sm_cap)) stop("a tensor map of shared memory");
    if (write && touches(address, bytes, B.weights, B.weight_bytes)) stop("a tile of a tensor into read-only weights");
  });
}
inline void start(const Tile& t, uint8_t* to, uint64_t* word) {
  engine::Incoming copy{word, to, reinterpret_cast<const void*>(uintptr_t(t.m.base)), t.sent(), t.m.data, true, [t, to](uint32_t a, uint32_t z) { bring(t, to, a, z); }, t.pieces()};
  engine::start(std::move(copy));
}

/* A GB10 has a routine of its own for the memory of other blocks, and for each multicast in a launch with a cluster dimension. It stops at some swizzles, with
 * INVALID_DESCRIPTOR_SWIZZLE_MODE, and at packed types, and leaves TF32 as it is in global memory. */
inline Map across(Map m) {
  if (m.type >= b4x16) stop("a tile of a packed type for another block, or by a multicast: a GB10 stops at it");
  if (m.swizzle > 3) stop("a tile for shared::cluster with a swizzle whose atoms are not of 16 bytes: a GB10 stops at it");
  if (m.type == tf32 || m.type == tf32_ftz) m.type = f32;
  return m;
}
template <uint32_t Rank, Space S>
inline void copy(uint32_t to, uint64_t map, const int32_t (&at)[5], uint32_t word) {
  uint8_t* const target = place<S>(to, 16);
  const Map m = target >= B.sm && target < B.sm + B.sm_size ? read_in(map, Rank) : across(read_in(map, Rank));
  const Tile t(m, at, target);
  check_global(t, false);
  start(t, place<S>(to, t.extent()), barrier<S>(word));
}
inline void gather4(uint32_t to, uint64_t map, const int32_t (&at)[5], uint32_t word) {
  const Map m = read_in(map, 2);
  uint8_t* const target = place<Space::cta>(to, 16);
  const Tile t(m, at, target, 4);
  check_global(t, false);
  start(t, place<Space::cta>(to, t.extent()), barrier<Space::cta>(word));
}
template <uint32_t Rank>
inline void multicast(uint32_t to, uint64_t map, const int32_t (&at)[5], uint32_t word, uint32_t mask) {
  const Map m = engine::here().given ? across(read_in(map, Rank)) : read_in(map, Rank);
  const Tile t(m, at, place<Space::cluster>(to, 16));
  check_global(t, false);
  uint8_t* const target = place<Space::cluster>(to, t.extent());
  uint8_t* const barrier_ = reinterpret_cast<uint8_t*>(barrier<Space::cluster>(word));
  for (uint32_t rank = 0; rank < 16; ++rank)
    if (mask >> rank & 1u) start(t, engine::at_rank(target, rank), reinterpret_cast<uint64_t*>(engine::at_rank(barrier_, rank)));
}

/* ---- to global memory ---- */

using Change = void (*)(uint8_t* to, const uint8_t* from, uint32_t bytes);
/* Sums of the two FTZ types: subnormal numbers are 0 with their sign, as operands and as the sum. */
struct F32Z {
  using Bits = uint32_t;
  template <Op O>
  static Bits of(Bits was, Bits value) { return atomic_sum<AddKind::f32>(was, value, true); }
};
template <Op O>
inline Change change(uint32_t type) {
  constexpr bool sum = O == Op::add, order = O == Op::min || O == Op::max, logic = O == Op::and_ || O == Op::or_ || O == Op::xor_;
  switch (type) {
    case u32: return reduce<Whole<uint32_t>, O>;
    case s32: if constexpr (sum || order || logic) return reduce<Whole<int32_t>, O>; break;
    case u64: if constexpr (sum || order || logic) return reduce<Whole<uint64_t>, O>; break;
    case s64: if constexpr (order) return reduce<Whole<int64_t>, O>; break;
    case f16: if constexpr (sum || order) return reduce<F16, O>; break;
    case bf16: if constexpr (sum || order) return reduce<BF16, O>; break;
    case f32: case tf32: if constexpr (sum) return reduce<F32, O>; break;
    case f64: if constexpr (sum) return reduce<F64, O>; break;
    case f32_ftz: case tf32_ftz: if constexpr (sum) return reduce<F32Z, O>; break;
  }
  stop("cp.reduce.async.bulk.tensor: a GB10 stops at this operation on the type of the tensor map");
}
inline void send(uint32_t rank, uint64_t map, const int32_t (&at)[5], uint32_t from, Change (*pick)(uint32_t)) {
  const Map m = read(map, rank);
  const Change how = pick(m.type);
  if (m.swizzle == 5) stop("a tile out of shared memory with CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B: a GB10 stops at it");
  if (m.type == b4x16_p64) stop("a tile out of shared memory of 16U4 with padding: a GB10 stops at it");
  const Tile t(m, at, place<Space::cta>(from, 16));
  for (uint32_t i = 0; i < rank; ++i)
    if (t.at[i] < 0) stop("a tile out of shared memory that starts before its tensor");
  check_global(t, true);
  engine::start_out(place<Space::cta>(from, t.extent()), t.extent(), [t, how](const uint8_t* data) {
    const uint64_t unit = t.m.stride[0];
    for (uint32_t b = 0; b < t.bytes(); b += 16) {
      const uint32_t line = b / t.width, x = b % t.width;
      const Tile::Row r = t.row(line);
      // Without an interleave dimension 0 ends with the 16 bytes that its last element is in.
      const uint64_t column = uint64_t(t.column(x / uint32_t(unit)));
      if (r.out || column >= t.m.dim[0]) continue;
      uint8_t chunk[16];
      for (uint32_t half = 0; half < 16; half += 8) memcpy(chunk + half, data + t.place(line, x + half), 8);
      if (t.m.data < 16) {  // the lower 6 bits of each byte, one behind the other
        for (uint32_t i = 0; i < 4; ++i) {
          const uint8_t* const four = chunk + 4 * i;
          const uint32_t v = (four[0] & 63u) | (four[1] & 63u) << 6 | (four[2] & 63u) << 12 | (four[3] & 63u) << 18;
          for (uint32_t j = 0; j < 3; ++j) chunk[3 * i + j] = uint8_t(v >> 8 * j);
        }
        how(reinterpret_cast<uint8_t*>(uintptr_t(r.from + column / 16 * 12)), chunk, 12);
        continue;
      }
      how(reinterpret_cast<uint8_t*>(uintptr_t(r.from + column * unit + x % unit)), chunk, 16);
    }
  });
}
inline Change whole_store(uint32_t) {
  return [](uint8_t* to, const uint8_t* from, uint32_t bytes) { memcpy(to, from, bytes); };
}
template <uint32_t Rank>
inline void copy_out(uint64_t map, const int32_t (&at)[5], uint32_t from) { send(Rank, map, at, from, whole_store); }
template <uint32_t Rank, Op O>
inline void reduce_out(uint64_t map, const int32_t (&at)[5], uint32_t from) { send(Rank, map, at, from, change<O>); }

template <uint32_t Rank>
inline void prefetch(uint64_t map, const int32_t (&)[5]) { read_in(map, Rank); }
inline void prefetch_map(uint64_t map) { descriptor(outside(map, false)); }

/* ---- tensormap ---- */

template <auto V, uint32_t Most>
constexpr uint32_t up_to() {
  static_assert(V >= 0 && V <= Most, "tensormap.replace: an immediate that ptxas does not take");
  return uint32_t(V);
}

inline uint64_t* change_at(uint32_t address) { return descriptor(place<Space::cta>(address, 128)); }
inline uint64_t* change_at(uint64_t address) {
  running_lane();
  if (address && touches(address, 128, B.sm, B.sm_cap)) return descriptor(reinterpret_cast<uint8_t*>(uintptr_t(address)));
  return descriptor(outside(address, true));
}
/* The descriptor is then the one that the driver gives for the new value. Its number says which dimension, where there are five of the field. */
enum class Part { global_address, rank, box_dim, global_dim, global_stride, element_stride, elemtype, interleave_layout, swizzle_mode, fill_mode, swizzle_atomicity };
template <Part P, class A>
inline void replace(A address, uint64_t value, uint32_t i = 0) {
  uint64_t* const d = change_at(address);
  tiled(d);
  const auto among = [value](uint64_t first, uint64_t last) { if (value < first || value > last) stop("tensormap.replace: a value that is out of range"); };
  const auto put = [d](uint32_t word, uint32_t bit, uint64_t mask, uint64_t v) { d[word] = (d[word] & ~(mask << bit)) | v << bit; };
  const uint32_t swizzle = uint32_t(d[kFields] >> kSwizzle) & 0xFu;
  switch (P) {
    case Part::global_address: d[kAddress] = value; break;
    case Part::rank: among(0, 4), put(kFields, kRank, 0xF, value + 1); break;  // one less than the number of dimensions
    case Part::box_dim: among(1, 256), put(kBox + i / 4, i % 4 * 16, 0xFFFF, value); break;
    case Part::global_dim: d[kDim + i] = value ? value : 1ull << 32; break;
    case Part::global_stride:
      if (i > 3) stop("tensormap.replace.tile.global_stride of a dimension past the fourth stride");
      if (value % 16 || value >> 40) stop("tensormap.replace: a stride that is no multiple of 16 or too long");
      d[kStride + i] = value;
      break;
    case Part::element_stride: among(1, 8), put(kStep, i * 8, 0xFF, value); break;
    case Part::elemtype: {  // PTX has another order than CUtensorMapDataType
      static constexpr uint8_t types[] = {u8, u16, u32, s32, u64, s64, f16, f32, f32_ftz, f64, bf16, tf32, tf32_ftz, b4x16, b4x16_p64, b6x16_p32};
      if (value >= sizeof types) stop("tensormap.replace.tile.elemtype: a type that CUtensorMapDataType does not have");
      uint32_t type = types[value];
      if (const uint32_t was = uint32_t(d[kFields] & 0xFFu); was == tf32 || was == tf32_ftz) {  // the mark of TF32 stays, as on a GB10
        if (type < f32 || type == f64 || type == bf16 || type >= b4x16) stop("tensormap.replace.tile.elemtype from TF32 to a type without it: a GB10 then stops at the copy");
        type = type == f32 || type == tf32 ? tf32 : tf32_ftz;
      }
      put(kFields, kType, 0xFF, type);
      break;
    }
    case Part::interleave_layout: among(0, 2), put(kFields, kInterleave, 0xF, value); break;
    // CUtensorMapSwizzle has one number for both. Here the size changes and the atoms stay, or the other way round.
    case Part::swizzle_mode:
      among(0, 3);
      if (value == 3 && swizzle > 3) break;
      if (swizzle > 3) stop("tensormap.replace.tile.swizzle_mode of a tensor map whose swizzle has other atoms than 16 bytes");
      put(kFields, kSwizzle, 0xF, value);
      break;
    case Part::fill_mode: among(0, 1), put(kFields, kFill, 0xF, value); break;
    case Part::swizzle_atomicity:
      among(0, 3);
      if (!value && swizzle < 3) break;
      if (swizzle < 3) stop("tensormap.replace.tile.swizzle_atomicity of a tensor map whose swizzle is not of 128 bytes");
      put(kFields, kSwizzle, 0xF, 3 + value);
      break;
  }
}
/* The class of the allocation, small or large, by CUtensorMapAllocClass. A copy here does the same with both: it stops at whatever is not bound. */
enum class Alloc : uint64_t { same, small, large };
template <class A>
inline void replace_class(A address, Alloc c) {
  uint64_t* const d = change_at(address);
  tiled(d);
  if (c != Alloc::same) d[kFields] = (d[kFields] & ~(3ull << kAlloc)) | uint64_t(c) << kAlloc;
}
/* A new address alone makes the class small, as on a GB10. */
template <class A>
inline void replace_address(A address, uint64_t value, Alloc c = Alloc::small) { replace_class(address, c), replace<Part::global_address>(address, value); }
template <class A>
inline bool is_large(A address) {
  const uint64_t* d;
  if constexpr (sizeof address == 4) d = change_at(address);
  else if (running_lane(); address && touches(address, 128, B.sm, B.sm_cap)) d = descriptor(reinterpret_cast<uint8_t*>(uintptr_t(address)));
  else d = descriptor(outside(address, false));
  tiled(d);
  return (d[kFields] >> kAlloc & 3u) == uint64_t(Alloc::large);
}
/* All lanes of the warp are there, and one of them copies. */
inline void copy_map(const char* site, uint64_t to, uint32_t from) {
  running_lane();
  warp_barrier(site, 0xFFFFFFFFu);
  uint64_t* const target = descriptor(outside(to, true));
  const uint64_t* const source = descriptor(place<Space::cta>(from, 128));
  if (B.cur->tid.x % 32u == 0) memcpy(target, source, 128);
  warp_barrier(site + 1, 0xFFFFFFFFu);
}
inline void acquire(uint64_t address) {
  descriptor(outside(address, false));
  proxy_fence();
}

}  // namespace emu::ptx::bulk::tensor

#endif

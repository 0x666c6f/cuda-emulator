// SPDX-License-Identifier: Apache-2.0
// What the name of a matrix product says: mma.sync, mma.sp.sync and mma.sp::ordered_metadata.sync of the PTX ISA 9.5, sections 9.7.16.5.14 and 9.7.16.6.3,
// and that of an instruction that loads, stores or transposes its operands.
// The compiler can work it out, or a program at run time. This header needs nothing else of the emulator. The instructions run by mma_sync.h.
#ifndef CUDA_EMU_MMA_FORMS_H
#define CUDA_EMU_MMA_FORMS_H

#include <stdint.h>

#include <string_view>

namespace emu::mma {

enum class Type : uint8_t { none, f64, f32, f16, bf16, tf32, e4m3, e5m2, e3m2, e2m3, e2m1, s32, u8, s8, u4, s4, b1, ue8m0, ue4m3 };

struct Form {
  enum Sparse : uint8_t { dense, any_order, ordered };  // mma, mma.sp, mma.sp::ordered_metadata
  enum Round : uint8_t { rn, rz, rm, rp };

  const char* refused = "not an mma.sync of the PTX ISA";  // null for an instruction that a GB10 (sm_121a) has
  uint16_t m = 0, n = 0, k = 0;
  Type d = Type::none, a = Type::none, b = Type::none, c = Type::none, scale = Type::none;
  uint8_t scales = 0;  // with .block_scale, how many a row of A and a column of B have: 1, 2 or 4
  Sparse sparse = dense;
  Round round = rn;
  bool saturate = false;         // .satfinite
  bool exclusive = false;        // b1: .xor, not .and
  bool a_columns = false;        // m8n8k4 with FP16: A is .col
  bool b_rows = false;           // and B is .row
  bool nibbles = false;          // e2m1 elements of 4 bits, as .kind::mxf4 and .kind::mxf4nvf4 have them. Else each has a byte

  constexpr int bits(Type t) const {
    switch (t) {
      case Type::f64: return 64;
      case Type::f32: case Type::tf32: case Type::s32: return 32;
      case Type::f16: case Type::bf16: return 16;
      case Type::u4: case Type::s4: return 4;
      case Type::b1: return 1;
      case Type::e2m1: return nibbles ? 4 : 8;
      default: return 8;
    }
  }
  // m8n8k4 with FP16 is four products at once.
  constexpr bool four() const { return a == Type::f16 && k == 4; }
  // How many registers of 32 bits a lane has of each operand.
  constexpr int d_words() const { return (four() ? 4 : 1) * m * n * bits(d) / 1024; }
  constexpr int c_words() const { return (four() ? 4 : 1) * m * n * bits(c) / 1024; }
  constexpr int a_words() const { return (four() ? 4 : 1) * m * (sparse == dense ? k : k / 2) * bits(a) / 1024; }
  constexpr int b_words() const { return (four() ? 4 : 1) * n * k * bits(b) / 1024; }

  constexpr bool operator==(const Form& o) const {
    return m == o.m && n == o.n && k == o.k && d == o.d && a == o.a && b == o.b && c == o.c && scale == o.scale && scales == o.scales && sparse == o.sparse &&
           round == o.round && saturate == o.saturate && exclusive == o.exclusive && a_columns == o.a_columns && b_rows == o.b_rows && nibbles == o.nibbles;
  }
  constexpr bool operator!=(const Form& o) const { return !(*this == o); }
};

namespace detail {
constexpr Type type_of(std::string_view t) {
  constexpr std::string_view names[] = {"", "f64", "f32", "f16", "bf16", "tf32", "e4m3", "e5m2", "e3m2", "e2m3", "e2m1", "s32", "u8", "s8", "u4", "s4", "b1", "ue8m0", "ue4m3"};
  for (int i = 1; i < int(sizeof names / sizeof names[0]); i++)
    if (t == names[i]) return Type(i);
  return Type::none;
}
constexpr bool small(Type t) { return t >= Type::e4m3 && t <= Type::e2m1; }
constexpr bool eight(Type t) { return t == Type::e4m3 || t == Type::e5m2; }

enum class Kind : uint8_t { none, f8f6f4, mxf8f6f4, mxf4, mxf4nvf4 };

// The rows of the syntax blocks, each with what a GB10 leaves out. Null for an instruction that it has.
constexpr const char* refusal(const Form& f, Kind kind, bool scaled, bool rounded, bool popc) {
  constexpr const char* shape = "the PTX ISA has no such shape for these types";
  constexpr const char* types = "the PTX ISA has no matrix product of these types";
  constexpr const char* unordered = "it takes ordered metadata only: mma.sp::ordered_metadata";
  const int k = f.k;
  const bool tall = f.m == 16 && f.n == 8, square = f.m == 8 && f.n == 8, dense = f.sparse == Form::dense;
  const bool same = f.d == f.c, fp = f.d == Type::f16 || f.d == Type::f32;
  if (!tall && !square) return shape;
  if (rounded && f.a != Type::f64) return "a rounding is for f64 only";
  if (popc != (f.a == Type::b1)) return ".popc is for b1, and b1 needs .xor.popc or .and.popc";
  if (scaled != (kind >= Kind::mxf8f6f4)) return ".block_scale goes with .kind::mxf8f6f4, .kind::mxf4 or .kind::mxf4nvf4";
  if ((f.a_columns || f.b_rows) && !f.four()) return "this shape has A by rows and B by columns: .row.col";

  if (kind != Kind::none) {
    if (!small(f.a) || !small(f.b) || !fp || !same) return types;
    if (kind == Kind::f8f6f4 || kind == Kind::mxf8f6f4) {
      const bool short_k = k == 16 && dense && kind == Kind::f8f6f4 && eight(f.a) && eight(f.b);  // ptxas takes the .kind there too
      if (!tall || (k != (dense ? 32 : 64) && !short_k)) return shape;
      if (f.sparse == Form::any_order) return unordered;
      if (kind == Kind::f8f6f4) return f.scale == Type::none ? nullptr : types;
      if (f.d != Type::f32 || f.scale != Type::ue8m0) return types;
      return f.scales == 1 ? nullptr : "mxf8f6f4 has .scale_vec::1X";
    }
    if (f.a != Type::e2m1 || f.b != Type::e2m1 || f.d != Type::f32) return types;
    if (!tall || k != (dense ? 64 : 128)) return shape;
    if (f.sparse == Form::any_order) return unordered;
    if (kind == Kind::mxf4) return f.scale != Type::ue8m0 ? types : f.scales == 2 ? nullptr : "mxf4 has .scale_vec::2X";
    if (f.scale == Type::ue8m0) return f.scales == 2 || f.scales == 4 ? nullptr : "mxf4nvf4 needs .scale_vec::2X or .scale_vec::4X";
    return f.scale != Type::ue4m3 ? types : f.scales == 4 ? nullptr : "ue4m3 scales need .scale_vec::4X";
  }
  if (f.scale != Type::none) return types;

  switch (f.a) {
    case Type::f64:
      if (f.b != Type::f64 || f.d != Type::f64 || !same || !dense) return types;
      return (square && k == 4) || (tall && (k == 4 || k == 8 || k == 16)) ? nullptr : shape;
    case Type::f16:
      if (f.b != Type::f16 || !fp || !(f.c == Type::f16 || f.c == Type::f32)) return types;
      if (square && k == 4 && dense) return f.c == Type::f32 && f.d == Type::f16 ? "with an f32 C, D is f32 too" : nullptr;
      if (!same) return types;
      return tall && (k == 16 || k == (dense ? 8 : 32)) ? nullptr : shape;
    case Type::bf16:
      if (f.b != Type::bf16 || f.d != Type::f32 || !same) return types;
      return tall && (k == 16 || k == (dense ? 8 : 32)) ? nullptr : shape;
    case Type::tf32:
      if (f.b != Type::tf32 || f.d != Type::f32 || !same) return types;
      return tall && (k == 8 || k == (dense ? 4 : 16)) ? nullptr : shape;
    case Type::e4m3:
    case Type::e5m2:
      if (!eight(f.b) || !fp || !same) return types;
      if (!tall || (dense ? k != 16 && k != 32 : k != 64)) return shape;
      return f.sparse == Form::any_order && f.d == Type::f16 ? unordered : nullptr;
    case Type::e3m2:
    case Type::e2m3:
    case Type::e2m1: return "these types need .kind::f8f6f4, .kind::mxf8f6f4, .kind::mxf4 or .kind::mxf4nvf4";
    case Type::u8:
    case Type::s8:
      if ((f.b != Type::u8 && f.b != Type::s8) || f.d != Type::s32 || !same) return types;
      if (!dense) return tall && (k == 32 || k == 64) ? nullptr : shape;
      return (square && k == 16) || (tall && (k == 16 || k == 32)) ? nullptr : shape;
    case Type::u4:
    case Type::s4:
      if ((f.b != Type::u4 && f.b != Type::s4) || f.d != Type::s32 || !same) return types;
      if (!dense) return tall && (k == 64 || k == 128) ? nullptr : shape;
      return (square && k == 32) || (tall && (k == 32 || k == 64)) ? nullptr : shape;
    case Type::b1:
      if (f.b != Type::b1 || f.d != Type::s32 || !same || !dense) return types;
      return (square && k == 128) || (tall && (k == 128 || k == 256)) ? nullptr : shape;
    default: return types;
  }
}
}  // namespace detail

// The parts of a name may stand in any order that keeps the layouts and the types in theirs, as in the assembler.
constexpr Form form(std::string_view name) {
  using namespace detail;
  Form f;
  const std::string_view all = name;
  if (all.substr(0, 5) == "wgmma") return f.refused = "wgmma is an instruction of sm_90a alone; a GB10 is an sm_121a", f;
  if (all.substr(0, 7) == "tcgen05") return f.refused = "tcgen05 needs tensor memory, which an sm_121a does not have", f;
  if (all.substr(0, 4) == "wmma") return f.refused = "wmma.mma has no fixed fragments: use mma_sync of mma.h", f;

  Kind kind = Kind::none;
  bool sync = false, aligned = false, scaled = false, rounded = false, both = false, popc = false, wrong = false;
  int layouts = 0, types = 0, part = 0;
  while (!name.empty()) {
    const size_t dot = name.find('.');
    const std::string_view t = name.substr(0, dot);
    name = dot == std::string_view::npos ? std::string_view() : name.substr(dot + 1);
    const Type type = type_of(t);
    if (part++ == 0) wrong |= t != "mma";
    else if (t == "sp" && f.sparse == Form::dense) f.sparse = Form::any_order;
    else if (t == "sp::ordered_metadata" && f.sparse == Form::dense) f.sparse = Form::ordered;
    else if (t == "sync" && !sync) sync = true;
    else if (t == "aligned" && !aligned) aligned = true;
    else if ((t == "row" || t == "col") && layouts < 2) {
      if (layouts++ == 0) f.a_columns = t == "col";
      else f.b_rows = t == "row";
    } else if (type != Type::none && types < 5) {
      (types == 0 ? f.d : types == 1 ? f.a : types == 2 ? f.b : types == 3 ? f.c : f.scale) = type;
      types++;
    } else if (t == "kind::f8f6f4" && kind == Kind::none) kind = Kind::f8f6f4;
    else if (t == "kind::mxf8f6f4" && kind == Kind::none) kind = Kind::mxf8f6f4;
    else if (t == "kind::mxf4" && kind == Kind::none) kind = Kind::mxf4;
    else if (t == "kind::mxf4nvf4" && kind == Kind::none) kind = Kind::mxf4nvf4;
    else if (t == "block_scale" && !scaled) scaled = true;
    else if ((t == "scale_vec::1X" || t == "scale_vec::2X" || t == "scale_vec::4X") && !f.scales) f.scales = uint8_t(t[11] - '0');
    else if (t == "satfinite" && !f.saturate) f.saturate = true;
    else if ((t == "rn" || t == "rz" || t == "rm" || t == "rp") && !rounded) {
      rounded = true;
      f.round = t == "rn" ? Form::rn : t == "rz" ? Form::rz : t == "rm" ? Form::rm : Form::rp;
    } else if ((t == "xor" || t == "and") && !both) {
      both = true;
      f.exclusive = t == "xor";
    } else if (t == "popc" && !popc) popc = true;
    else if (!f.m && t.size() > 5 && t[0] == 'm') {  // m16n8k32
      uint16_t* const parts[] = {&f.m, &f.n, &f.k};
      const char letters[] = {'m', 'n', 'k'};
      int at = -1;
      for (const char c : t) {
        if (at < 2 && c == letters[at + 1]) at++;
        else if (at >= 0 && c >= '0' && c <= '9' && *parts[at] < 1000) *parts[at] = uint16_t(10 * *parts[at] + (c - '0'));
        else wrong = true;
      }
      wrong |= at != 2;
    } else wrong = true;
  }
  if (wrong || !sync || !aligned || layouts != 2 || types < 4 || both != popc) return f;  // refused as it was
  if (kind == Kind::mxf8f6f4 && !f.scales) f.scales = 1;
  if (kind == Kind::mxf4 && !f.scales) f.scales = 2;
  if (f.scales && kind < Kind::mxf8f6f4) return f.refused = ".scale_vec goes with .block_scale", f;
  f.nibbles = kind == Kind::mxf4 || kind == Kind::mxf4nvf4;
  if (f.saturate && f.d != Type::s32) return f.refused = ".satfinite is for whole numbers", f;
  if (f.saturate && f.a == Type::b1) return f.refused = "b1 has no .satfinite", f;
  f.refused = refusal(f, kind, scaled, rounded, popc);
  return f;
}

/* ---- ldmatrix, stmatrix and movmatrix: sections 9.7.16.5.15 to 9.7.16.5.17. They run by mma_rows.h. ---- */

struct Rows {
  enum What : uint8_t { load, store, move };
  enum Kind : uint8_t { b16, b8, b6x16_p32, b4x16_p64, s4 };  // the elements in memory: the last three are widened to 8 bits, and s4 keeps its sign

  const char* refused = "not an ldmatrix, stmatrix or movmatrix of the PTX ISA";  // null for an instruction that a GB10 has
  What what = load;
  Kind kind = b16;
  uint8_t m = 0, n = 0, count = 1;  // count matrices of m x n
  bool transposed = false;

  // How many registers a lane has, how many lanes give the address of a row, and what a row takes. It is as large as its alignment.
  constexpr int registers() const { return count * m * n * (kind == b16 ? 16 : 8) / 1024; }
  constexpr int addresses() const { return what == move ? 0 : count * (m == 16 && n == 16 ? 16 : 8); }
  constexpr int bytes() const { return kind == s4 ? 8 : 16; }
  constexpr bool operator==(const Rows& o) const { return what == o.what && kind == o.kind && m == o.m && n == o.n && count == o.count && transposed == o.transposed; }
};

constexpr Rows rows(std::string_view name) {
  Rows f;
  bool sync = false, aligned = false, shared = false, counted = false, typed = false, wrong = false;
  std::string_view from;
  for (int part = 0; !name.empty(); part++) {
    const size_t dot = name.find('.');
    const std::string_view t = name.substr(0, dot);
    name = dot == std::string_view::npos ? std::string_view() : name.substr(dot + 1);
    if (part == 0) {
      wrong |= t != "ldmatrix" && t != "stmatrix" && t != "movmatrix";
      f.what = t == "stmatrix" ? Rows::store : t == "movmatrix" ? Rows::move : Rows::load;
    } else if (t == "sync" && !sync) sync = true;
    else if (t == "aligned" && !aligned) aligned = true;
    else if ((t == "shared" || t == "shared::cta") && !shared && f.what != Rows::move) shared = true;
    else if (t == "trans" && !f.transposed) f.transposed = true;
    else if ((t == "x1" || t == "x2" || t == "x4") && !counted && f.what != Rows::move) counted = true, f.count = uint8_t(t[1] - '0');
    else if (t == "x8") return f.refused = ".x8 is not in the PTX ISA: ptxas takes it, but writes the instruction of .x1", f;
    else if ((t == "m8n8" || t == "m16n16" || t == "m8n16" || t == "m16n8") && !f.m) f.m = t[1] == '8' ? 8 : 16, f.n = t.back() == '8' ? 8 : 16;
    else if ((t == "b8x16" || t == "s8") && from.empty() && !typed) from = t;
    else if ((t == "b16" || t == "b8") && from.empty() && !typed) typed = true, f.kind = t == "b16" ? Rows::b16 : Rows::b8;
    else if ((t == "b6x16_p32" || t == "b4x16_p64") && from == "b8x16" && !typed) typed = true, f.kind = t[1] == '6' ? Rows::b6x16_p32 : Rows::b4x16_p64;
    else if (t == "s4" && from == "s8" && !typed) typed = true, f.kind = Rows::s4;
    else wrong = true;
  }
  if (wrong || !sync || !aligned || !f.m || !typed || (!counted && f.what != Rows::move)) return f;  // refused as it was
  constexpr const char *shape = "the PTX ISA has no such shape for this instruction and type", *trans = "this shape needs .trans", *plain = "this shape has no .trans";
  const bool small = f.m == 8 && f.n == 8 && f.kind == Rows::b16;
  const char* why = nullptr;
  if (f.what == Rows::move) why = !small ? shape : f.transposed ? nullptr : "movmatrix needs .trans";
  else if (small) why = nullptr;
  else if (f.what == Rows::store) why = f.m == 16 && f.n == 8 && f.kind == Rows::b8 ? (f.transposed ? nullptr : trans) : shape;
  else if (f.m == 16 && f.n == 16 && f.kind != Rows::b16 && f.kind != Rows::s4) why = f.count == 4 ? "m16n16 has .x1 and .x2" : f.transposed ? nullptr : trans;
  else if (f.m == 8 && f.n == 16 && f.kind > Rows::b8) why = f.transposed ? plain : nullptr;
  else why = shape;
  f.refused = why;
  return f;
}

}  // namespace emu::mma
#endif

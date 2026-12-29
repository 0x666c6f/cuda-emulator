// SPDX-License-Identifier: Apache-2.0
// The inputs of the functions with an operand that is no float, or a result that is none. The same text for the GPU and the CPU.
#pragma once
#include <stdint.h>
#include <string.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#define TABLE static __device__
#define WITH_TABLE __device__
#else
#define BOTH
#define TABLE static
#define WITH_TABLE
#endif

BOTH inline uint32_t mixed(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ v >> 27) * 0x94D049BB133111EBull;
  return uint32_t(v ^ v >> 31);
}
BOTH inline uint32_t code(float v) { uint32_t w; memcpy(&w, &v, 4); return w; }

namespace norm_cases {
// The inputs, the same text for the GPU and the CPU. First the named cases, then random vectors.
constexpr int kMax = 70;
constexpr uint32_t kCount = 1u << 24;
constexpr uint32_t Q = 0x7FC00000, S = 0x7F800001, I = 0x7F800000, N = 0x80000000, ONE = 0x3F800000, BIG = 0x7F7FFFFF, MIN = 0x00800000, SUB = 0x007FFFFF;
// X(name, dim, the words of the components)
#define NORM_CASES(X) \
  X(zeros, 3, 0, N, 0) X(minus_zero, 1, N) X(one, 1, ONE) X(minus_one, 1, N | ONE) X(three_four, 2, 0x40400000, 0xC0800000) \
  X(four_twos, 4, 0x40000000, 0x40000000, 0x40000000, 0x40000000) X(zero_and_one, 5, 0, N, ONE, 0, 0) \
  X(nan, 1, Q) X(nans, 3, Q, N | Q, 0xFFC12345) X(snan, 1, S) X(minus_snan, 2, N | S, 0) X(nan_first, 3, Q, ONE, ONE) \
  X(nan_last, 3, ONE, ONE, Q) X(nan_and_zero, 2, Q, 0) X(nan_and_big, 2, BIG, Q) X(nan_and_sub, 2, 1, Q) \
  X(inf, 1, I) X(minus_inf, 3, 0, N | I, ONE) X(infs, 2, I, N | I) X(inf_nan, 2, I, Q) X(nan_inf, 2, Q, N | I) X(snan_inf, 3, S, ONE, I) \
  X(inf_last_of_nine, 9, Q, 0, 0, 0, 0, 0, 0, 0, I) \
  X(big, 1, BIG) X(big_two, 2, BIG, BIG) X(big_four, 4, BIG, N | BIG, BIG, BIG) X(big_one, 2, BIG, ONE) X(half_big_four, 4, 0x7EFFFFFF, 0x7EFFFFFF, 0x7EFFFFFF, 0x7EFFFFFF) \
  X(e127_e127, 2, 0x7F000000, 0x7F000000) X(e64_twice, 2, 0x5F800000, 0x5F800000) \
  X(sub_least, 1, 1) X(sub_two, 2, 1, 1) X(sub_four, 4, 1, N | 1, 1, 1) X(sub_most, 1, SUB) X(sub_mixed, 3, SUB, 0x00000400, 0) \
  X(min_one, 1, MIN) X(min_sub, 2, MIN, SUB) X(sub_and_one, 2, 1, ONE) X(sub_and_big, 2, SUB, BIG) X(three_four_sub, 2, 3, 4) \
  X(lost_first, 2, 0x39800000, ONE) X(lost_many, 9, ONE, 0x39800000, 0x39800000, 0x39800000, 0x39800000, 0x39800000, 0x39800000, 0x39800000, 0x39800000) \
  X(twice_largest, 4, 0x3F8CCCCD, 0x40400001, 0x3F8CCCCD, 0x40400001) X(dim_zero, 0, 0xC0400000, ONE) X(dim_negative, -3, 0x40400000, ONE) X(dim_one_of_two, 1, 0x40400000, I)
// Writes the words and returns dim
BOTH inline int vector(uint32_t i, uint32_t* p) {
  for (int k = 0; k < kMax; ++k) p[k] = 0;
  uint32_t at = 0;
#define X(name, dim, ...) if (i == at++) { const uint32_t c[] = {__VA_ARGS__}; for (uint32_t k = 0; k < sizeof c / 4; ++k) p[k] = c[k]; return dim; }
  NORM_CASES(X)
#undef X
  const uint64_t seed = uint64_t(i) << 8;
  const uint32_t r = mixed(seed), base = mixed(seed + 1), kind = r & 7u;
  const int dim = r >> 8 & 3u ? 1 + int((r >> 10) % 9u) : 1 + int((r >> 10) % uint32_t(kMax));
  const uint32_t at_edge[] = {0, 1, SUB, MIN, 0x7E7FFFFF, 0x7E800000, BIG, ONE}, special[] = {0, N, 1, N | SUB, I, N | I, Q, N | S};
  for (int k = 0; k < dim; ++k) {
    const uint32_t v = mixed(seed + 2 + k), w = mixed(~(seed + 2 + k));
    switch (kind) {
      case 0: p[k] = v; break;                                                                   // any word
      case 1: case 2: p[k] = (base & 0x7F800000u) + (v & 0x807FFFFFu); break;                    // one binade
      case 3: p[k] = (((base & 0x7FFFFFFFu) - ((w % 26u) << 23)) & 0x7FFFFFFFu) | (v & N); break;  // up to 25 binades below
      case 4: p[k] = v & (N | SUB) >> (w & 15u) ; break;                                         // subnormals
      case 5: p[k] = 0x7E000000u + (v & 0x80FFFFFFu) + ((w & 1u) << 23); if ((p[k] & 0x7FFFFFFFu) > BIG) p[k] = BIG; break;  // near the overflow
      case 6: p[k] = w & 7u ? (base & 0x7F800000u) + (v & 0x807FFFFFu) : special[v & 7u]; break; // with special values
      default: p[k] = w & 3u ? at_edge[base & 7u] | (v & N) : at_edge[v & 7u]; break;            // equal largest ones
    }
  }
  return dim;
}
}  // namespace norm_cases

namespace order_cases {
// The inputs, the same text for the GPU and the CPU: orders against special numbers, the places where the method changes, then random pairs.
constexpr uint32_t kCount = 1u << 23;
#define CASE_ORDERS -2147483647 - 1, -1000, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 100, 127, 128, 255, 256, 1000, 2000
#define CASE_WORDS 0x00000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x00800001, 0x0DA24260, 0x1E3CE508, 0x28346BDC, 0x33800000, 0x38000000, 0x3A000000, 0x3AB504F3, 0x3AB504F4, 0x3F000000, 0x3F800000, 0x3FD96AC4, \
  0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000, 0x41000000, 0x41000001, 0x41200000, 0x42C80000, 0x447A0000, 0x47CE4880, 0x4B800000, 0x7149F2CA, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000
constexpr uint32_t kOrders = 32, kWords = 33, kSpecial = kOrders * kWords * 2;  // both signs
constexpr uint32_t kEdges = 300 * 4 * 17 * 2;  // orders 2 to 301, four boundaries, the 8 numbers on each side, both signs
struct Pair { int n; uint32_t x; };
BOTH inline Pair pair(uint32_t i) {
  if (i < kSpecial) {
    const int n[] = {CASE_ORDERS};
    const uint32_t x[] = {CASE_WORDS};
    return {n[i / (2 * kWords)], x[i / 2 % kWords] | (i & 1u) << 31};
  }
  i -= kSpecial;
  if (i < kEdges) {
    const uint32_t sign = i & 1u, near = i / 2 % 17, kind = i / 34 % 4;
    const int n = 2 + int(i / 136);
    uint32_t top = n;  // the order from which the recurrence goes down: n + floor(sqrt(40 n)), made even
    while ((top + 1 - n) * (top + 1 - n) <= 40u * n) ++top;
    const float at = kind == 0 ? float(n + (n > 4)) : kind == 1 ? float(n) : kind == 2 ? float(top & ~1u) * 1e-14f : 0x1.6a09e6p-12f;
    return {n, (code(at) + near - 8u) | sign << 31};
  }
  const uint32_t r = mixed(uint64_t(i) * 3), s = mixed(uint64_t(i) * 3 + 1), t = mixed(uint64_t(i) * 3 + 2);
  const int n = r & 7u ? int((r >> 4) % 24u) - 1 : int((r >> 4) % 400u) - 8;
  switch (r >> 28 & 3u) {
    case 0: return {n, t};                                                             // any word
    case 1: return {n, (t & 0x807FFFFFu) + 0x34000000u + ((s % 40u) << 23)};           // 2^-23 to 2^17
    case 2: return {n, code(float(n + 2) * (0.5f + float(s & 0xFFFFFFu) * 0x1p-23f)) | (t & 0x80000000u)};  // near the order
    default: return {n, code(float(s % 8192u) * 0.125f) | (t & 0x80000000u)};          // eighths
  }
}
}  // namespace order_cases

namespace power_cases {
// Made by exact arithmetic: the largest FP32 x with x^n <= 2^e, for n = 1 to 300 and e = 128, -126, -128, -149, -150.
TABLE const uint32_t kNear[300][5] = {
  {0x7F7FFFFF, 0x007FFFFF, 0x001FFFFF, 0x00000000, 0x00000000},
  {0x5F7FFFFF, 0x20000000, 0x1F800000, 0x1A3504F3, 0x19FFFFFF},
  {0x54CB2FF5, 0x2A7FFFFF, 0x2A214517, 0x26A14517, 0x267FFFFF},
  {0x4F7FFFFF, 0x2FB504F3, 0x2F800000, 0x2CD744FC, 0x2CB504F3},
  {0x4C420300, 0x32DEDC66, 0x32A8E5A2, 0x3093088C, 0x307FFFFF},
  {0x4A214517, 0x34FFFFFF, 0x34CB2FF5, 0x330FACD6, 0x32FFFFFF},
  {0x489C08A3, 0x367FFFFF, 0x3652017F, 0x34D2017F, 0x34BE350F},
  {0x477FFFFF, 0x379837F0, 0x37800000, 0x3625FED6, 0x361837F0},
  {0x469550D2, 0x387FFFFF, 0x385B7457, 0x372E2E5D, 0x37214517},
  {0x45DEDC66, 0x3928E5A2, 0x3913088C, 0x38092FDF, 0x37FFFFFF},
  {0x4546F6C8, 0x39BAD03E, 0x39A4B16F, 0x38AF67A9, 0x38A4B16F},
  {0x44CB2FF5, 0x3A3504F3, 0x3A214517, 0x393FC886, 0x393504F3},
  {0x44661B18, 0x3A9E6DD0, 0x3A8E676E, 0x39B9E8FD, 0x39B041D8},
  {0x440D52CE, 0x3AFFFFFF, 0x3AE7DD81, 0x3A23F418, 0x3A1C08A3},
  {0x43B9401E, 0x3B420300, 0x3B30E285, 0x3A860DBB, 0x3A7FFFFF},
  {0x43800000, 0x3B8B95C1, 0x3B7FFFFF, 0x3ACE248C, 0x3AC5672A},
  {0x4338BF62, 0x3BC06FA1, 0x3BB15DC6, 0x3B16ACBE, 0x3B10A7A2},
  {0x430A3F65, 0x3BFFFFFF, 0x3BED0620, 0x3B532A10, 0x3B4B2FF5},
  {0x42D550A8, 0x3C253D7E, 0x3C199CF7, 0x3B8ECDE0, 0x3B89B03A},
  {0x42A8E5A2, 0x3C4FEFC5, 0x3C420300, 0x3BBB6728, 0x3BB504F3},
  {0x4288BC24, 0x3C7FFFFF, 0x3C6FA569, 0x3BEFA569, 0x3BE7DD81},
  {0x4261AFF6, 0x3C9AA2AC, 0x3C913127, 0x3C15D6DF, 0x3C113127},
  {0x423D63E0, 0x3CB7C485, 0x3CAD04BD, 0x3C37C485, 0x3C324FE6},
  {0x42214517, 0x3CD744FC, 0x3CCB2FF5, 0x3C5D93CD, 0x3C5744FC},
  {0x420B1A20, 0x3CF8FFEA, 0x3CEB916A, 0x3C83993B, 0x3C7FFFFF},
  {0x41F2B535, 0x3D0E676E, 0x3D070293, 0x3C9A42D9, 0x3C9633F3},
  {0x41D5E46D, 0x3D214517, 0x3D1932D7, 0x3CB2B5EA, 0x3CAE2E5D},
  {0x41BE350F, 0x3D3504F3, 0x3D2C4675, 0x3CCCDEF4, 0x3CC7DC8E},
  {0x41AA84FF, 0x3D49932E, 0x3D402A6A, 0x3CE8A887, 0x3CE329D0},
  {0x4199FCB9, 0x3D5EDC66, 0x3D54CC01, 0x3D02FDEA, 0x3CFFFFFF},
  {0x418BF9C5, 0x3D74CDD9, 0x3D6A190B, 0x3D126099, 0x3D0F2406},
  {0x41800000, 0x3D85AAC3, 0x3D800000, 0x3D227043, 0x3D1EF532},
  {0x416B5EC5, 0x3D913127, 0x3D8B380F, 0x3D3320D0, 0x3D2F67A9},
  {0x4159799A, 0x3D9CF1FC, 0x3D96ACBE, 0x3D446642, 0x3D406FA1},
  {0x4149D9B5, 0x3DA8E5A2, 0x3DA25688, 0x3D5634D0, 0x3D52017F},
  {0x413C2042, 0x3DB504F3, 0x3DAE2E5D, 0x3D6880FF, 0x3D6411F0},
  {0x413000DE, 0x3DC14942, 0x3DBA2DA0, 0x3D7B3FB2, 0x3D7695F7},
  {0x41253D7E, 0x3DCDAC5B, 0x3DC64E23, 0x3D87331A, 0x3D84C17F},
  {0x411BA359, 0x3DDA287E, 0x3DD28A2B, 0x3D90F525, 0x3D8E676E},
  {0x4113088C, 0x3DE6B859, 0x3DDEDC66, 0x3D9AE116, 0x3D9837F0},
  {0x410B4A52, 0x3DF35705, 0x3DEB3FE9, 0x3DA4F248, 0x3DA22E67},
  {0x41044B9F, 0x3E000000, 0x3DF7B029, 0x3DAF2457, 0x3DAC4675},
  {0x40FBE80C, 0x3E065792, 0x3E02147D, 0x3DB9731C, 0x3DB67BF5},
  {0x40F05DC6, 0x3E0CB054, 0x3E085344, 0x3DC3DAAD, 0x3DC0CB04},
  {0x40E5D557, 0x3E13088C, 0x3E0E92A6, 0x3DCE5760, 0x3DCB2FF5},
  {0x40DC30C7, 0x3E195EA3, 0x3E14D10A, 0x3DD8E5C2, 0x3DD5A758},
  {0x40D3565F, 0x3E1FB12C, 0x3E1B0CF7, 0x3DE3829A, 0x3DE02DF4},
  {0x40CB2FF5, 0x3E25FED6, 0x3E214517, 0x3DEE2AE7, 0x3DEAC0C6},
  {0x40C3AA58, 0x3E2C4675, 0x3E277835, 0x3DF8DBDB, 0x3DF55CFF},
  {0x40BCB4DA, 0x3E3286F5, 0x3E2DA535, 0x3E01C96C, 0x3E000000},
  {0x40B640EF, 0x3E38BF62, 0x3E33CB1A, 0x3E0726BA, 0x3E0553AC},
  {0x40B041D8, 0x3E3EEEDC, 0x3E39E8FD, 0x3E0C84B6, 0x3E0AA863},
  {0x40AAAC63, 0x3E45149E, 0x3E3FFE10, 0x3E11E257, 0x3E0FFD18},
  {0x40A576B0, 0x3E4B2FF5, 0x3E460997, 0x3E173EA4, 0x3E1550D2},
  {0x40A09805, 0x3E514043, 0x3E4C0AEE, 0x3E1C98BA, 0x3E1AA2AC},
  {0x409C08A3, 0x3E5744FC, 0x3E52017F, 0x3E21EFC8, 0x3E1FF1D2},
  {0x4097C1A6, 0x3E5D3DA5, 0x3E57ECC7, 0x3E27430A, 0x3E253D7E},
  {0x4093BCE9, 0x3E6329D0, 0x3E5DCC52, 0x3E2C91D0, 0x3E2A84FF},
  {0x408FF4EC, 0x3E69091F, 0x3E639FBA, 0x3E31DB77, 0x3E2FC7AE},
  {0x408C64C2, 0x3E6EDB40, 0x3E6966A5, 0x3E371F67, 0x3E3504F3},
  {0x408907FD, 0x3E749FEB, 0x3E6F20C5, 0x3E3C5D1A, 0x3E3A3C43},
  {0x4085DA9D, 0x3E7A56E7, 0x3E74CDD9, 0x3E419412, 0x3E3F6D21},
  {0x4082D90A, 0x3E800000, 0x3E7A6DA7, 0x3E46C3DD, 0x3E449717},
  {0x40800000, 0x3E82CD86, 0x3E800000, 0x3E4BEC14, 0x3E49B9BD},
  {0x407A9912, 0x3E8593F6, 0x3E82C25E, 0x3E510C5B, 0x3E4ED4B3},
  {0x407577ED, 0x3E885344, 0x3E857DDF, 0x3E56245C, 0x3E53E7A3},
  {0x407097AD, 0x3E8B0B65, 0x3E883275, 0x3E5B33CC, 0x3E58F23F},
  {0x406BF3DA, 0x3E8DBC53, 0x3E8AE018, 0x3E603A67, 0x3E5DF440},
  {0x40678862, 0x3E90660B, 0x3E8D86C3, 0x3E6537EF, 0x3E62ED69},
  {0x4063518A, 0x3E93088C, 0x3E902670, 0x3E6A2C30, 0x3E67DD81},
  {0x405F4BE8, 0x3E95A3D7, 0x3E92BF20, 0x3E6F16F9, 0x3E6CC457},
  {0x405B7457, 0x3E9837F0, 0x3E9550D2, 0x3E73F821, 0x3E71A1BF},
  {0x4057C7F5, 0x3E9AC4DC, 0x3E97DB8B, 0x3E78CF83, 0x3E767593},
  {0x4054441A, 0x3E9D4AA2, 0x3E9A5F50, 0x3E7D9CFF, 0x3E7B3FB2},
  {0x4050E653, 0x3E9FC94B, 0x3E9CDC26, 0x3E81303E, 0x3E800000},
  {0x404DAC5B, 0x3EA240E1, 0x3E9F5216, 0x3E838CF2, 0x3E825B32},
  {0x404A941C, 0x3EA4B16F, 0x3EA1C129, 0x3E85E491, 0x3E84B166},
  {0x40479BA5, 0x3EA71B01, 0x3EA42969, 0x3E883715, 0x3E870293},
  {0x4044C129, 0x3EA97DA6, 0x3EA68AE3, 0x3E8A8478, 0x3E894EB3},
  {0x40420300, 0x3EABD96A, 0x3EA8E5A2, 0x3E8CCCB6, 0x3E8B95C1},
  {0x403F5F9A, 0x3EAE2E5D, 0x3EAB39B5, 0x3E8F0FCC, 0x3E8DD7BB},
  {0x403CD588, 0x3EB07C90, 0x3EAD8728, 0x3E914DB9, 0x3E90149E},
  {0x403A6371, 0x3EB2C411, 0x3EAFCE0C, 0x3E93867E, 0x3E924C69},
  {0x40380815, 0x3EB504F3, 0x3EB20E70, 0x3E95BA1B, 0x3E947F1E},
  {0x4035C248, 0x3EB73F46, 0x3EB44863, 0x3E97E893, 0x3E96ACBE},
  {0x403390F3, 0x3EB9731C, 0x3EB67BF5, 0x3E9A11E9, 0x3E98D54B},
  {0x4031730F, 0x3EBBA087, 0x3EB8A939, 0x3E9C3621, 0x3E9AF8C9},
  {0x402F67A9, 0x3EBDC799, 0x3EBAD03E, 0x3E9E553F, 0x3E9D173C},
  {0x402D6DDA, 0x3EBFE866, 0x3EBCF116, 0x3EA06F4A, 0x3E9F30A9},
  {0x402B84CA, 0x3EC20300, 0x3EBF0BD3, 0x3EA28448, 0x3EA14517},
  {0x4029ABB1, 0x3EC41779, 0x3EC12087, 0x3EA49440, 0x3EA3548C},
  {0x4027E1CF, 0x3EC625E5, 0x3EC32F44, 0x3EA69F39, 0x3EA55F0E},
  {0x40262672, 0x3EC82E56, 0x3EC5381A, 0x3EA8A53B, 0x3EA764A6},
  {0x402478F2, 0x3ECA30E0, 0x3EC73B1E, 0x3EAAA64F, 0x3EA9655B},
  {0x4022D8B0, 0x3ECC2D96, 0x3EC93861, 0x3EACA27D, 0x3EAB6135},
  {0x40214517, 0x3ECE248C, 0x3ECB2FF5, 0x3EAE99D0, 0x3EAD583E},
  {0x401FBD9A, 0x3ED015D3, 0x3ECD21EC, 0x3EB08C50, 0x3EAF4A80},
  {0x401E41B4, 0x3ED2017F, 0x3ECF0E59, 0x3EB27A08, 0x3EB13802},
  {0x401CD0E7, 0x3ED3E7A3, 0x3ED0F54D, 0x3EB46301, 0x3EB320D0},
  {0x401B6ABC, 0x3ED5C852, 0x3ED2D6DC, 0x3EB64746, 0x3EB504F3},
  {0x401A0EC3, 0x3ED7A39E, 0x3ED4B316, 0x3EB826E2, 0x3EB6E475},
  {0x4018BC91, 0x3ED9799A, 0x3ED68A0E, 0x3EBA01E0, 0x3EB8BF62},
  {0x401773C1, 0x3EDB4A59, 0x3ED85BD6, 0x3EBBD84A, 0x3EBA95C3},
  {0x401633F3, 0x3EDD15EC, 0x3EDA287E, 0x3EBDAA2C, 0x3EBC67A4},
  {0x4014FCCD, 0x3EDEDC66, 0x3EDBF019, 0x3EBF7791, 0x3EBE350F},
  {0x4013CDF8, 0x3EE09DD9, 0x3EDDB2B9, 0x3EC14083, 0x3EBFFE10},
  {0x4012A723, 0x3EE25A56, 0x3EDF706D, 0x3EC30510, 0x3EC1C2B1},
  {0x40118800, 0x3EE411F0, 0x3EE12948, 0x3EC4C541, 0x3EC382FE},
  {0x40107044, 0x3EE5C4B7, 0x3EE2DD5A, 0x3EC68123, 0x3EC53F02},
  {0x400F5FA9, 0x3EE772BC, 0x3EE48CB4, 0x3EC838C1, 0x3EC6F6C8},
  {0x400E55EC, 0x3EE91C11, 0x3EE63766, 0x3EC9EC27, 0x3EC8AA5C},
  {0x400D52CE, 0x3EEAC0C6, 0x3EE7DD81, 0x3ECB9B5F, 0x3ECA59C9},
  {0x400C5611, 0x3EEC60ED, 0x3EE97F15, 0x3ECD4677, 0x3ECC051A},
  {0x400B5F7B, 0x3EEDFC95, 0x3EEB1C32, 0x3ECEED78, 0x3ECDAC5B},
  {0x400A6ED5, 0x3EEF93CE, 0x3EECB4E8, 0x3ED09070, 0x3ECF4F97},
  {0x400983EA, 0x3EF126A9, 0x3EEE4945, 0x3ED22F68, 0x3ED0EED8},
  {0x40089E87, 0x3EF2B535, 0x3EEFD95B, 0x3ED3CA6E, 0x3ED28A2B},
  {0x4007BE7D, 0x3EF43F81, 0x3EF16537, 0x3ED5618B, 0x3ED4219B},
  {0x4006E39D, 0x3EF5C59E, 0x3EF2ECE9, 0x3ED6F4CB, 0x3ED5B532},
  {0x40060DBB, 0x3EF7479A, 0x3EF4707F, 0x3ED8843B, 0x3ED744FC},
  {0x40053CAD, 0x3EF8C584, 0x3EF5F009, 0x3EDA0FE3, 0x3ED8D104},
  {0x4004704A, 0x3EFA3F6A, 0x3EF76B94, 0x3EDB97D1, 0x3EDA5954},
  {0x4003A86C, 0x3EFBB55C, 0x3EF8E32F, 0x3EDD1C0F, 0x3EDBDDF9},
  {0x4002E4EE, 0x3EFD2766, 0x3EFA56E7, 0x3EDE9CA7, 0x3EDD5EFB},
  {0x400225AC, 0x3EFE9598, 0x3EFBC6CA, 0x3EE019A5, 0x3EDEDC66},
  {0x40016A83, 0x3F000000, 0x3EFD32E7, 0x3EE19313, 0x3EE05645},
  {0x4000B354, 0x3F00B354, 0x3EFE9B49, 0x3EE308FD, 0x3EE1CCA3},
  {0x40000000, 0x3F0164D1, 0x3F000000, 0x3EE47B6C, 0x3EE33F89},
  {0x3FFEA0CD, 0x3F02147D, 0x3F00B08B, 0x3EE5EA6B, 0x3EE4AF02},
  {0x3FFD48D9, 0x3F02C25E, 0x3F015F4D, 0x3EE75605, 0x3EE61B18},
  {0x3FFBF7EB, 0x3F036E7A, 0x3F020C4B, 0x3EE8BE44, 0x3EE783D6},
  {0x3FFAADCE, 0x3F0418D8, 0x3F02B78D, 0x3EEA2332, 0x3EE8E946},
  {0x3FF96A4F, 0x3F04C17F, 0x3F036118, 0x3EEB84D8, 0x3EEA4B70},
  {0x3FF82D3C, 0x3F056873, 0x3F0408F2, 0x3EECE342, 0x3EEBAA60},
  {0x3FF6F666, 0x3F060DBB, 0x3F04AF22, 0x3EEE3E79, 0x3EED0620},
  {0x3FF5C59E, 0x3F06B15E, 0x3F0553AC, 0x3EEF9686, 0x3EEE5EB7},
  {0x3FF49ABA, 0x3F075360, 0x3F05F697, 0x3EF0EB73, 0x3EEFB431},
  {0x3FF3758E, 0x3F07F3C8, 0x3F0697E8, 0x3EF23D4A, 0x3EF10697},
  {0x3FF255F2, 0x3F08929B, 0x3F0737A5, 0x3EF38C14, 0x3EF255F2},
  {0x3FF13BBE, 0x3F092FDF, 0x3F07D5D4, 0x3EF4D7DB, 0x3EF3A24B},
  {0x3FF026CD, 0x3F09CB99, 0x3F087279, 0x3EF620A7, 0x3EF4EBAB},
  {0x3FEF16F9, 0x3F0A65CF, 0x3F090D9A, 0x3EF76682, 0x3EF6321B},
  {0x3FEE0C20, 0x3F0AFE85, 0x3F09A73C, 0x3EF8A975, 0x3EF775A5},
  {0x3FED0620, 0x3F0B95C1, 0x3F0A3F65, 0x3EF9E988, 0x3EF8B651},
  {0x3FEC04D7, 0x3F0C2B89, 0x3F0AD61A, 0x3EFB26C5, 0x3EF9F427},
  {0x3FEB0825, 0x3F0CBFE1, 0x3F0B6B5E, 0x3EFC6133, 0x3EFB2F31},
  {0x3FEA0FED, 0x3F0D52CE, 0x3F0BFF38, 0x3EFD98DC, 0x3EFC6776},
  {0x3FE91C11, 0x3F0DE455, 0x3F0C91AD, 0x3EFECDC8, 0x3EFD9CFF},
  {0x3FE82C73, 0x3F0E747A, 0x3F0D22C0, 0x3EFFFFFF, 0x3EFECFD5},
  {0x3FE740F9, 0x3F0F0343, 0x3F0DB276, 0x3F0097C5, 0x3EFFFFFF},
  {0x3FE65988, 0x3F0F90B5, 0x3F0E40D5, 0x3F012E38, 0x3F0096C3},
  {0x3FE57605, 0x3F101CD3, 0x3F0ECDE0, 0x3F01C35D, 0x3F012C39},
  {0x3FE49657, 0x3F10A7A2, 0x3F0F599D, 0x3F025737, 0x3F01C064},
  {0x3FE3BA68, 0x3F113127, 0x3F0FE40F, 0x3F02E9CC, 0x3F02534A},
  {0x3FE2E21E, 0x3F11B965, 0x3F106D3B, 0x3F037B1D, 0x3F02E4EE},
  {0x3FE20D63, 0x3F124062, 0x3F10F525, 0x3F040B30, 0x3F037553},
  {0x3FE13C22, 0x3F12C622, 0x3F117BD1, 0x3F049A08, 0x3F04047E},
  {0x3FE06E45, 0x3F134AA8, 0x3F120144, 0x3F0527A9, 0x3F049272},
  {0x3FDFA3B8, 0x3F13CDF8, 0x3F128580, 0x3F05B416, 0x3F051F32},
  {0x3FDEDC66, 0x3F145018, 0x3F13088C, 0x3F063F53, 0x3F05AAC3},
  {0x3FDE183D, 0x3F14D10A, 0x3F138A69, 0x3F06C964, 0x3F063527},
  {0x3FDD5729, 0x3F1550D2, 0x3F140B1D, 0x3F07524B, 0x3F06BE63},
  {0x3FDC9918, 0x3F15CF75, 0x3F148AAB, 0x3F07DA0D, 0x3F074679},
  {0x3FDBDDF9, 0x3F164CF6, 0x3F150916, 0x3F0860AD, 0x3F07CD6E},
  {0x3FDB25BA, 0x3F16C959, 0x3F158663, 0x3F08E62E, 0x3F085344},
  {0x3FDA704B, 0x3F1744A1, 0x3F160294, 0x3F096A94, 0x3F08D7FE},
  {0x3FD9BD9C, 0x3F17BED2, 0x3F167DAE, 0x3F09EDE2, 0x3F095BA1},
  {0x3FD90D9D, 0x3F1837F0, 0x3F16F7B5, 0x3F0A701A, 0x3F09DE2F},
  {0x3FD8603F, 0x3F18AFFE, 0x3F1770AB, 0x3F0AF141, 0x3F0A5FAB},
  {0x3FD7B573, 0x3F1926FF, 0x3F17E893, 0x3F0B7159, 0x3F0AE018},
  {0x3FD70D2B, 0x3F199CF7, 0x3F185F72, 0x3F0BF066, 0x3F0B5F7B},
  {0x3FD66759, 0x3F1A11E9, 0x3F18D54B, 0x3F0C6E6B, 0x3F0BDDD5},
  {0x3FD5C3EF, 0x3F1A85D8, 0x3F194A20, 0x3F0CEB69, 0x3F0C5B29},
  {0x3FD522E1, 0x3F1AF8C9, 0x3F19BDF5, 0x3F0D6766, 0x3F0CD77B},
  {0x3FD48421, 0x3F1B6ABC, 0x3F1A30CE, 0x3F0DE263, 0x3F0D52CE},
  {0x3FD3E7A3, 0x3F1BDBB7, 0x3F1AA2AC, 0x3F0E5C63, 0x3F0DCD24},
  {0x3FD34D5B, 0x3F1C4BBC, 0x3F1B1394, 0x3F0ED56A, 0x3F0E4680},
  {0x3FD2B53D, 0x3F1CBACD, 0x3F1B8388, 0x3F0F4D79, 0x3F0EBEE5},
  {0x3FD21F3F, 0x3F1D28EF, 0x3F1BF28C, 0x3F0FC494, 0x3F0F3656},
  {0x3FD18B53, 0x3F1D9623, 0x3F1C60A2, 0x3F103ABE, 0x3F0FACD6},
  {0x3FD0F971, 0x3F1E026D, 0x3F1CCDCC, 0x3F10AFFA, 0x3F102266},
  {0x3FD0698D, 0x3F1E6DD0, 0x3F1D3A0F, 0x3F112449, 0x3F10970B},
  {0x3FCFDB9D, 0x3F1ED84E, 0x3F1DA56C, 0x3F1197AE, 0x3F110AC6},
  {0x3FCF4F97, 0x3F1F41EA, 0x3F1E0FE6, 0x3F120A2D, 0x3F117D9B},
  {0x3FCEC571, 0x3F1FAAA7, 0x3F1E7981, 0x3F127BC8, 0x3F11EF8B},
  {0x3FCE3D22, 0x3F201287, 0x3F1EE23E, 0x3F12EC81, 0x3F126099},
  {0x3FCDB6A1, 0x3F20798E, 0x3F1F4A21, 0x3F135C5A, 0x3F12D0C7},
  {0x3FCD31E4, 0x3F20DFBD, 0x3F1FB12C, 0x3F13CB57, 0x3F134019},
  {0x3FCCAEE4, 0x3F214517, 0x3F201761, 0x3F143979, 0x3F13AE90},
  {0x3FCC2D96, 0x3F21A99F, 0x3F207CC3, 0x3F14A6C3, 0x3F141C30},
  {0x3FCBADF4, 0x3F220D58, 0x3F20E154, 0x3F151338, 0x3F1488F9},
  {0x3FCB2FF5, 0x3F227043, 0x3F214517, 0x3F157ED9, 0x3F14F4EF},
  {0x3FCAB390, 0x3F22D262, 0x3F21A80F, 0x3F15E9A9, 0x3F156014},
  {0x3FCA38BF, 0x3F2333BA, 0x3F220A3D, 0x3F1653AB, 0x3F15CA6A},
  {0x3FC9BF7A, 0x3F23944B, 0x3F226BA4, 0x3F16BCE0, 0x3F1633F3},
  {0x3FC947B9, 0x3F23F418, 0x3F22CC46, 0x3F17254B, 0x3F169CB2},
  {0x3FC8D175, 0x3F245323, 0x3F232C26, 0x3F178CED, 0x3F1704A9},
  {0x3FC85CA7, 0x3F24B16F, 0x3F238B46, 0x3F17F3CA, 0x3F176BD9},
  {0x3FC7E949, 0x3F250EFD, 0x3F23E9A7, 0x3F1859E2, 0x3F17D245},
  {0x3FC77754, 0x3F256BD1, 0x3F24474C, 0x3F18BF39, 0x3F1837F0},
  {0x3FC706C1, 0x3F25C7EB, 0x3F24A438, 0x3F1923D0, 0x3F189CDA},
  {0x3FC6978A, 0x3F26234F, 0x3F25006C, 0x3F1987AA, 0x3F190107},
  {0x3FC629A8, 0x3F267DFD, 0x3F255BEA, 0x3F19EAC8, 0x3F196478},
  {0x3FC5BD17, 0x3F26D7F9, 0x3F25B6B4, 0x3F1A4D2C, 0x3F19C72E},
  {0x3FC551CF, 0x3F273144, 0x3F2610CD, 0x3F1AAED8, 0x3F1A292D},
  {0x3FC4E7CB, 0x3F2789E0, 0x3F266A36, 0x3F1B0FCE, 0x3F1A8A76},
  {0x3FC47F05, 0x3F27E1CF, 0x3F26C2F2, 0x3F1B7011, 0x3F1AEB0B},
  {0x3FC41779, 0x3F283913, 0x3F271B01, 0x3F1BCFA1, 0x3F1B4AEE},
  {0x3FC3B120, 0x3F288FAE, 0x3F277267, 0x3F1C2E81, 0x3F1BAA20},
  {0x3FC34BF4, 0x3F28E5A2, 0x3F27C925, 0x3F1C8CB3, 0x3F1C08A3},
  {0x3FC2E7F2, 0x3F293AF1, 0x3F281F3D, 0x3F1CEA39, 0x3F1C667A},
  {0x3FC28514, 0x3F298F9C, 0x3F2874B0, 0x3F1D4713, 0x3F1CC3A6},
  {0x3FC22356, 0x3F29E3A5, 0x3F28C980, 0x3F1DA345, 0x3F1D2028},
  {0x3FC1C2B1, 0x3F2A370E, 0x3F291DB0, 0x3F1DFECF, 0x3F1D7C03},
  {0x3FC16322, 0x3F2A89D9, 0x3F297141, 0x3F1E59B4, 0x3F1DD739},
  {0x3FC104A4, 0x3F2ADC08, 0x3F29C434, 0x3F1EB3F4, 0x3F1E31CA},
  {0x3FC0A732, 0x3F2B2D9B, 0x3F2A168C, 0x3F1F0D93, 0x3F1E8BB8},
  {0x3FC04AC9, 0x3F2B7E96, 0x3F2A684A, 0x3F1F6691, 0x3F1EE506},
  {0x3FBFEF63, 0x3F2BCEF9, 0x3F2AB96F, 0x3F1FBEF0, 0x3F1F3DB5},
  {0x3FBF94FD, 0x3F2C1EC6, 0x3F2B09FE, 0x3F2016B2, 0x3F1F95C6},
  {0x3FBF3B93, 0x3F2C6DFF, 0x3F2B59F7, 0x3F206DD8, 0x3F1FED3B},
  {0x3FBEE31F, 0x3F2CBCA4, 0x3F2BA95D, 0x3F20C463, 0x3F204416},
  {0x3FBE8B9F, 0x3F2D0AB9, 0x3F2BF831, 0x3F211A57, 0x3F209A58},
  {0x3FBE350F, 0x3F2D583E, 0x3F2C4675, 0x3F216FB3, 0x3F20F003},
  {0x3FBDDF6B, 0x3F2DA535, 0x3F2C9429, 0x3F21C479, 0x3F214517},
  {0x3FBD8AAE, 0x3F2DF1A0, 0x3F2CE150, 0x3F2218AB, 0x3F219998},
  {0x3FBD36D6, 0x3F2E3D7F, 0x3F2D2DEB, 0x3F226C4B, 0x3F21ED85},
  {0x3FBCE3DF, 0x3F2E88D4, 0x3F2D79FC, 0x3F22BF59, 0x3F2240E1},
  {0x3FBC91C5, 0x3F2ED3A2, 0x3F2DC583, 0x3F2311D8, 0x3F2293AD},
  {0x3FBC4086, 0x3F2F1DE8, 0x3F2E1083, 0x3F2363C8, 0x3F22E5EA},
  {0x3FBBF01D, 0x3F2F67A9, 0x3F2E5AFD, 0x3F23B52B, 0x3F23379A},
  {0x3FBBA087, 0x3F2FB0E5, 0x3F2EA4F1, 0x3F240603, 0x3F2388BF},
  {0x3FBB51C1, 0x3F2FF99F, 0x3F2EEE62, 0x3F245650, 0x3F23D958},
  {0x3FBB03C9, 0x3F3041D8, 0x3F2F3751, 0x3F24A615, 0x3F242969},
  {0x3FBAB69A, 0x3F308990, 0x3F2F7FBF, 0x3F24F552, 0x3F2478F2},
  {0x3FBA6A32, 0x3F30D0CA, 0x3F2FC7AE, 0x3F254409, 0x3F24C7F4},
  {0x3FBA1E8E, 0x3F311786, 0x3F300F1E, 0x3F25923A, 0x3F251671},
  {0x3FB9D3AC, 0x3F315DC6, 0x3F305611, 0x3F25DFE8, 0x3F25646B},
  {0x3FB98987, 0x3F31A38B, 0x3F309C88, 0x3F262D14, 0x3F25B1E1},
  {0x3FB9401E, 0x3F31E8D7, 0x3F30E285, 0x3F2679BE, 0x3F25FED6},
  {0x3FB8F76D, 0x3F322DA9, 0x3F312808, 0x3F26C5E9, 0x3F264B4B},
  {0x3FB8AF73, 0x3F327205, 0x3F316D14, 0x3F271195, 0x3F269741},
  {0x3FB8682B, 0x3F32B5EA, 0x3F31B1A8, 0x3F275CC3, 0x3F26E2B9},
  {0x3FB82195, 0x3F32F95A, 0x3F31F5C7, 0x3F27A775, 0x3F272DB5},
  {0x3FB7DBAC, 0x3F333C57, 0x3F323972, 0x3F27F1AC, 0x3F277835},
  {0x3FB79670, 0x3F337EE1, 0x3F327CA8, 0x3F283B68, 0x3F27C23B},
  {0x3FB751DC, 0x3F33C0F9, 0x3F32BF6D, 0x3F2884AC, 0x3F280BC7},
  {0x3FB70DF0, 0x3F3402A1, 0x3F3301C0, 0x3F28CD78, 0x3F2854DC},
  {0x3FB6CAA8, 0x3F3443DA, 0x3F3343A4, 0x3F2915CE, 0x3F289D7A},
  {0x3FB68802, 0x3F3484A4, 0x3F338518, 0x3F295DAE, 0x3F28E5A2},
  {0x3FB645FC, 0x3F34C502, 0x3F33C61E, 0x3F29A51A, 0x3F292D56},
  {0x3FB60494, 0x3F3504F3, 0x3F3406B8, 0x3F29EC12, 0x3F297495},
  {0x3FB5C3C8, 0x3F354479, 0x3F3446E6, 0x3F2A3298, 0x3F29BB63},
  {0x3FB58395, 0x3F358395, 0x3F3486A9, 0x3F2A78AD, 0x3F2A01BF},
  {0x3FB543F9, 0x3F35C248, 0x3F34C602, 0x3F2ABE51, 0x3F2A47AA},
  {0x3FB504F3, 0x3F360093, 0x3F3504F3, 0x3F2B0386, 0x3F2A8D26},
  {0x3FB4C67F, 0x3F363E77, 0x3F35437C, 0x3F2B484E, 0x3F2AD233},
  {0x3FB4889D, 0x3F367BF5, 0x3F35819E, 0x3F2B8CA8, 0x3F2B16D4},
  {0x3FB44B4B, 0x3F36B90E, 0x3F35BF5A, 0x3F2BD096, 0x3F2B5B07},
  {0x3FB40E85, 0x3F36F5C3, 0x3F35FCB1, 0x3F2C1418, 0x3F2B9ED0},
  {0x3FB3D24B, 0x3F373215, 0x3F3639A5, 0x3F2C5731, 0x3F2BE22D},
  {0x3FB3969B, 0x3F376E05, 0x3F367636, 0x3F2C99E0, 0x3F2C2522},
  {0x3FB35B72, 0x3F37A993, 0x3F36B265, 0x3F2CDC27, 0x3F2C67AD},
  {0x3FB320D0, 0x3F37E4C1, 0x3F36EE32, 0x3F2D1E07, 0x3F2CA9D2},
  {0x3FB2E6B1, 0x3F381F8F, 0x3F3729A0, 0x3F2D5F80, 0x3F2CEB8F},
  {0x3FB2AD16, 0x3F3859FF, 0x3F3764AE, 0x3F2DA093, 0x3F2D2CE7},
  {0x3FB273FB, 0x3F389411, 0x3F379F5D, 0x3F2DE142, 0x3F2D6DDA},
  {0x3FB23B5F, 0x3F38CDC6, 0x3F37D9B0, 0x3F2E218D, 0x3F2DAE68},
  {0x3FB20340, 0x3F390720, 0x3F3813A5, 0x3F2E6176, 0x3F2DEE94},
  {0x3FB1CB9E, 0x3F39401E, 0x3F384D3F, 0x3F2EA0FC, 0x3F2E2E5D},
  {0x3FB19476, 0x3F3978C2, 0x3F38867D, 0x3F2EE021, 0x3F2E6DC5},
  {0x3FB15DC6, 0x3F39B10C, 0x3F38BF62, 0x3F2F1EE6, 0x3F2EACCD},
  {0x3FB1278E, 0x3F39E8FD, 0x3F38F7ED, 0x3F2F5D4C, 0x3F2EEB75},
  {0x3FB0F1CC, 0x3F3A2097, 0x3F393020, 0x3F2F9B53, 0x3F2F29BE},
  {0x3FB0BC7D, 0x3F3A57DA, 0x3F3967FA, 0x3F2FD8FC, 0x3F2F67A9},
  {0x3FB087A2, 0x3F3A8EC6, 0x3F399F7E, 0x3F301648, 0x3F2FA536},
  {0x3FB05338, 0x3F3AC55D, 0x3F39D6AC, 0x3F305338, 0x3F2FE268},
  {0x3FB01F3E, 0x3F3AFB9F, 0x3F3A0D84, 0x3F308FCC, 0x3F301F3E},
  {0x3FAFEBB2, 0x3F3B318E, 0x3F3A4408, 0x3F30CC06, 0x3F305BB8},
  {0x3FAFB893, 0x3F3B6728, 0x3F3A7A38, 0x3F3107E7, 0x3F3097D9},
  {0x3FAF85E1, 0x3F3B9C71, 0x3F3AB014, 0x3F31436E, 0x3F30D3A1},
  {0x3FAF5399, 0x3F3BD168, 0x3F3AE59F, 0x3F317E9D, 0x3F310F10},
  {0x3FAF21BA, 0x3F3C060D, 0x3F3B1AD7, 0x3F31B974, 0x3F314A27},
  {0x3FAEF043, 0x3F3C3A63, 0x3F3B4FBF, 0x3F31F3F5, 0x3F3184E8},
  {0x3FAEBF32, 0x3F3C6E68, 0x3F3B8456, 0x3F322E1F, 0x3F31BF52},
  {0x3FAE8E88, 0x3F3CA21F, 0x3F3BB89E, 0x3F3267F4, 0x3F31F966},
  {0x3FAE5E41, 0x3F3CD588, 0x3F3BEC97, 0x3F32A175, 0x3F323326},
  {0x3FAE2E5D, 0x3F3D08A3, 0x3F3C2042, 0x3F32DAA2, 0x3F326C91},
  {0x3FADFEDC, 0x3F3D3B71, 0x3F3C539F, 0x3F33137B, 0x3F32A5A9},
  {0x3FADCFBB, 0x3F3D6DF3, 0x3F3C86B0, 0x3F334C02, 0x3F32DE6F},
  {0x3FADA0F9, 0x3F3DA02A, 0x3F3CB974, 0x3F338438, 0x3F3316E2},
  {0x3FAD7296, 0x3F3DD216, 0x3F3CEBED, 0x3F33BC1C, 0x3F334F04},
  {0x3FAD4490, 0x3F3E03B7, 0x3F3D1E1B, 0x3F33F3B0, 0x3F3386D5},
  {0x3FAD16E7, 0x3F3E350F, 0x3F3D4FFF, 0x3F342AF4, 0x3F33BE57},
  {0x3FACE999, 0x3F3E661E, 0x3F3D819A, 0x3F3461E8, 0x3F33F589},
  {0x3FACBCA4, 0x3F3E96E5, 0x3F3DB2EB, 0x3F34988F, 0x3F342C6C},
  {0x3FAC9009, 0x3F3EC763, 0x3F3DE3F4, 0x3F34CEE7, 0x3F346301},
  {0x3FAC63C6, 0x3F3EF79B, 0x3F3E14B6, 0x3F3504F3, 0x3F349949},
  {0x3FAC37DA, 0x3F3F278D, 0x3F3E4530, 0x3F353AB2, 0x3F34CF44},
  {0x3FAC0C44, 0x3F3F5738, 0x3F3E7564, 0x3F357024, 0x3F3504F3},
};
// The inputs, the same text for the GPU and the CPU: exponents against special numbers, both sides of the overflow and underflow, then random pairs.
constexpr uint32_t kCount = 1u << 24;
#define POWER_EXPONENTS -2147483647 - 1, -2147483647, -2147483646, -1073741825, -1073741824, -65537, -65536, -1001, -1000, -256, -255, -151, -150, -149, -148, -129, -128, -127, -126, -65, -64, -33, -32, -31, -16, -9, -8, -7, -5, -4, -3, -2, -1, \
  0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 32, 33, 64, 65, 126, 127, 128, 129, 148, 149, 150, 151, 255, 256, 1000, 1001, 65536, 65537, 1073741824, 1073741825, 2147483646, 2147483647
#define POWER_NUMBERS 0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x00200000, 0x003FFFFF, 0x00400000, 0x007FFFFF, 0x00800000, 0x00800001, 0x1F800000, 0x20000000, 0x3E800000, 0x3F000000, 0x3F7FFFFE, 0x3F7FFFFF, 0x3F800000, 0x3F800001, \
  0x3F800002, 0x3FC00000, 0x40000000, 0x40400000, 0x41200000, 0x5F7FFFFF, 0x5F800000, 0x7E800000, 0x7F000000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FBFFFFF, 0x7FC00000, 0x7FC12345
constexpr uint32_t kPowers = 66, kNumbers = 33, kSpecial = kPowers * kNumbers * 2, kEdges = 300 * 5 * 17 * 4;
struct Pair { uint32_t x; int n; };
WITH_TABLE inline Pair pair(uint32_t i) {
  if (i < kSpecial) {
    const int n[] = {POWER_EXPONENTS};
    const uint32_t x[] = {POWER_NUMBERS};
    static_assert(sizeof n / 4 == kPowers && sizeof x / 4 == kNumbers, "the sizes");
    return {x[i / 2 % kNumbers] | (i & 1u) << 31, n[i / (2 * kNumbers)]};
  }
  i -= kSpecial;
  if (i < kEdges) {  // 8 numbers on each side, both signs of both
    const int n = 1 + int(i / 340);
    return {(kNear[n - 1][i / 68 % 5] + i / 4 % 17 - 8u) | (i & 1u) << 31, i & 2u ? -n : n};
  }
  const uint32_t r = mixed(uint64_t(i) * 3), s = mixed(uint64_t(i) * 3 + 1), t = mixed(uint64_t(i) * 3 + 2);
  const int small = int(s % 41u) - 20, wide = int(s % 1201u) - 600;
  switch (r & 7u) {
    case 0: return {t, int(s)};                                                                  // any two words
    case 1: return {t, wide};
    case 2: case 3: return {t, small};
    case 4: return {(t & 0x80FFFFFFu) + 0x3F000000u, wide};                                      // 1/2 to 2
    case 5: return {(0x3F800000u + int(t % 4096u) - 2048) | (r & 0x80000000u), int(s) >> (r >> 8 & 15u)};  // beside 1, with large powers
    default: return {(t & 0x807FFFFFu) + 0x37800000u + ((r >> 8 & 31u) << 23), small};           // 2^-16 to 2^16
  }
}
}  // namespace power_cases

namespace exponent_cases {
// 256 exponents and 23 subnormal ones, each with 4 words on each side, both signs, then special words.
constexpr uint32_t kNormal = 256 * 9 * 2, kLow = 23 * 9 * 2, kOther = 16, kCases = kNormal + kLow + kOther;
BOTH inline uint32_t word(uint32_t i) {
  const uint32_t other[kOther] = {0, 0x80000000, 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FBFFFFF, 0xFFBFFFFF, 0x7FC00000, 0xFFC00000, 0x7FC12345, 0xFFFFFFFF, 0x7FFFFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x3F800000};
  const uint32_t sign = (i & 1u) << 31;
  if (i < kNormal) return ((((i / 18u) << 23) + i / 2u % 9u - 4u) & 0x7FFFFFFFu) | sign;
  i -= kNormal;
  if (i < kLow) return (((1u << i / 18u) + i / 2u % 9u - 4u) & 0x7FFFFFFFu) | sign;
  return other[i - kLow];
}
}  // namespace exponent_cases

namespace whole_cases {
// Ties and their neighbors, the powers of two with theirs, both signs, then named words.
constexpr uint32_t kTies = 4096 * 3 * 2, kPowers = 256 * 9 * 2, kOther = 24, kCases = kTies + kPowers + kOther;
BOTH inline uint32_t bits_of(float v) { union { float f; uint32_t w; } u; u.f = v; return u.w; }
BOTH inline uint32_t word(uint32_t i) {
  const uint32_t other[kOther] = {0, 0x80000000, 1, 0x80000001, 0x7FFFFF, 0x807FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000, 0x7FC12345, 0xFFFFFFFF,
                                  0x4EFFFFFF, 0x4F000000, 0xCF000000, 0xCF000001, 0x5EFFFFFF, 0x5F000000, 0xDEFFFFFF, 0xDF000000, 0xDF000001, 0x7F7FFFFF};
  const uint32_t sign = (i & 1u) << 31;
  if (i < kTies) {  // k + 1/2 for k below 2048, then those in the last binades that have halves
    const uint32_t k = i / 6u;
    return (bits_of(k < 2048u ? float(k) + 0.5f : k < 3072u ? 4194304.0f + float(k) + 0.5f : 8388607.5f - float(k - 3072u)) + i / 2u % 3u - 1u) | sign;
  }
  i -= kTies;
  if (i < kPowers) return ((((i / 18u) << 23) + i / 2u % 9u - 4u) & 0x7FFFFFFFu) | sign;
  return other[i - kPowers];
}
}  // namespace whole_cases

// The sets. Each case gives kWords[set] words. Of the first three the sample is the first 2^20 cases, and all are kAll[set]. Of the others it is a list, and all are the 2^32 words.
enum Set { NORM, ORDER, POWER, EXPONENT, ROUND, RINT, FABS, ABS, kSets };
#define SET_NAMES "norm", "order", "power", "ilogb", "lround", "lrint", "fabs", "abs"
constexpr int kWords[] = {2, 2, 1, 1, 2, 2, 1, 1};
constexpr uint64_t kAll[] = {norm_cases::kCount, order_cases::kCount, power_cases::kCount, 1ull << 32, 1ull << 32, 1ull << 32, 1ull << 32, 1ull << 32};
constexpr uint32_t kSample[] = {1u << 20, 1u << 20, 1u << 20, exponent_cases::kCases, whole_cases::kCases, whole_cases::kCases, exponent_cases::kCases, exponent_cases::kCases};
BOTH inline float number(uint32_t w) { float v; memcpy(&v, &w, 4); return v; }
BOTH inline uint32_t input(int set, uint32_t i, bool all) { return all ? i : set == ROUND || set == RINT ? whole_cases::word(i) : exponent_cases::word(i); }
BOTH inline void halves(uint32_t* out, long long v) { out[0] = uint32_t(v), out[1] = uint32_t(uint64_t(v) >> 32); }
// The answers for case i, by the names of CUDA. False if a long function and its long long one differ, or two names of abs.
#define ANSWER(set, i, all, out, vector_on_stack)                                                                                      \
  bool same = true;                                                                                                                    \
  if (set == NORM) {                                                                                                                   \
    uint32_t p[norm_cases::kMax];                                                                                                      \
    const int n = norm_cases::vector(i, p);                                                                                            \
    vector_on_stack;                                                                                                                   \
    out[0] = code(normf(n, f)), out[1] = code(rnormf(n, f));                                                                           \
  } else if (set == ORDER) {                                                                                                           \
    const order_cases::Pair p = order_cases::pair(i);                                                                                  \
    out[0] = code(jnf(p.n, number(p.x))), out[1] = code(ynf(p.n, number(p.x)));                                                        \
  } else if (set == POWER) {                                                                                                           \
    const power_cases::Pair p = power_cases::pair(i);                                                                                  \
    out[0] = code(powif(number(p.x), p.n));                                                                                            \
  } else {                                                                                                                             \
    const float x = number(input(set, i, all));                                                                                        \
    if (set == EXPONENT) out[0] = uint32_t(ilogbf(x));                                                                                 \
    if (set == ROUND) halves(out, lroundf(x)), same = lroundf(x) == llroundf(x);                                                       \
    if (set == RINT) halves(out, lrintf(x)), same = lrintf(x) == llrintf(x);                                                           \
    if (set == FABS) out[0] = code(fabsf(x));                                                                                          \
    if (set == ABS) out[0] = code(abs(x)), same = out[0] == code(::abs(x)) && out[0] == code(std::abs(x));                             \
  }

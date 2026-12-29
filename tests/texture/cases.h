// The cases of the texture test, drawn from their numbers with integers and exact products: the same on every machine.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

struct Draw { // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int below(int n) { return (int)((next() >> 33) % (unsigned)n); }
  int in(int low, int high) { return low + below(high - low + 1); }
  float unit() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }                      // 24 bits from 0 to 1
  float span(int low, int high) { return (float)in(low * 65536, high * 65536) * (1.0f / 65536.0f); }
  float number(int low, int high) { // one draw in a statement: compilers differ in which argument they work out first
    const float size = (float)((next() >> 41) + 8388608u) * (1.0f / 8388608.0f);
    const bool negative = below(2);
    const int exponent = in(low, high);
    return scale(negative ? -size : size, exponent);
  }
  template <class T, size_t N>
  T of(const T (&a)[N]) { return a[below((int)N)]; }
  static float scale(float v, int e) {
    for (; e > 0; e--) v *= 2.0f;
    for (; e < 0; e++) v *= 0.5f;
    return v;
  }
};
struct Case {
  char name[160];
  int op, kind, bits, channels, read, number, types, sparse, resource, w, h, d, levels, flags, pitch;
  int address[3], filter, normalized, srgb, mip_filter, seamless;
  float border[4], bias, low, high;
  std::vector<unsigned char> texels;
  std::vector<Query> queries;
};
inline int side(int n, int level) { return n >> level ? n >> level : 1; }
inline float from_bits(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

constexpr int kRandom = 23 * 128, kThresholds = 192, kSpecial = 48, kTyped = 24, kRefused = 8, kFine = 192;
constexpr int kCases = kRandom + kThresholds + kSpecial + kTyped + kRefused + kFine;
constexpr int kQueries = 384;

struct Format {
  const char* name;
  int kind, bits, read;
};
const Format kFormats[12] = {{"f32", 2, 32, 0}, {"f16", 2, 16, 0}, {"un8", 1, 8, 1}, {"sn8", 0, 8, 1}, {"un16", 1, 16, 1}, {"sn16", 0, 16, 1},
                             {"u8", 1, 8, 0}, {"s8", 0, 8, 0}, {"u16", 1, 16, 0}, {"s16", 0, 16, 0}, {"u32", 1, 32, 0}, {"s32", 0, 32, 0}};
const char* const kOps[OPS] = {"tex1Dfetch", "tex1D", "tex2D", "tex3D", "tex1DLayered", "tex2DLayered", "tex2Dgather", "tex1DLod", "tex2DLod", "tex3DLod",
                               "tex1DLayeredLod", "tex2DLayeredLod", "tex1DGrad", "tex2DGrad", "tex1DLayeredGrad", "tex2DLayeredGrad",
                               "texCubemap", "texCubemapLayered", "texCubemapLod", "texCubemapLayeredLod", "tex3DGrad", "texCubemapGrad", "texCubemapLayeredGrad"};
inline bool cubes(int op) { return op >= CUBE && op != G3D; }
inline int dimensions(int op) { return op == T3D || op == L3D || op == G3D ? 3 : op == T1D || op == T1DL || op == L1D || op == L1DL || op == G1D || op == G1DL || op == FETCH1D ? 1 : 2; }
inline bool layers(int op) { return op == T1DL || op == T2DL || op == L1DL || op == L2DL || op == G1DL || op == G2DL || op == CUBEL || op == LCUBEL || op == GCUBEL; }
inline bool stacked(const Case& c) { return c.flags & (cudaArrayLayered | cudaArrayCubemap); }

inline void texels_of(Case& c, Draw& r, bool special, int least = -9, int most = 9) {
  for (int l = 0; l < c.levels; l++) {
    const int n = side(c.w, l) * side(c.h, l) * (stacked(c) ? c.d : side(c.d, l)) * c.channels;
    for (int i = 0; i < n; i++) {
      uint32_t u = (uint32_t)(r.next() >> 32);
      if (c.kind == 2 && c.bits == 32 && !special) {
        const float f = r.number(least, most);
        memcpy(&u, &f, 4);
      }
      if (c.kind == 2 && c.bits == 16 && !special) u = (u & 0x83FFu) | (uint32_t)(15 + r.in(least < -14 ? -14 : least, most > 15 ? 15 : most)) << 10;
      if (c.kind == 2 && special && r.below(2)) {
        static const uint32_t a[] = {0, 0x80000000u, 1, 0x807FFFFFu, 0x00800000u, 0x80800000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0xFFC12345u, 0x7FC00000u, 0x3F800000u};
        static const uint32_t b[] = {0, 0x8000u, 1, 0x83FFu, 0x0400u, 0x8400u, 0x7BFFu, 0xFBFFu, 0x7C00u, 0xFC00u, 0x7C01u, 0xFE12u, 0x7E00u, 0x3C00u};
        u = c.bits == 32 ? r.of(a) : r.of(b);
      }
      for (int b = 0; b < c.bits; b += 8) c.texels.push_back((unsigned char)(u >> b));
    }
  }
}
inline float place_of(Draw& r, int n, bool normalized) {
  static const uint32_t odd[] = {0x80000000u, 0x7FC00000u, 0x7F800000u, 0xFF800000u, 0x000116C2u, 0x800116C2u, 0x7149F2CAu, 0xF149F2CAu, 0x4F000000u, 0xCF000000u};
  const int kind = r.below(32);
  if (kind == 0) return from_bits(r.of(odd));
  // no product next to a sum: some compilers would round the two once
  float v = kind < 18 ? r.unit() * (float)n : kind < 26 ? r.span(-2, 3) * (float)n : (float)r.in(-4 * n, 6 * n) * 0.5f;
  if (normalized) v /= (float)n; // rounded once, by both compilers
  return v;
}
inline void describe(Case& c, const char* format) {
  snprintf(c.name, sizeof c.name, "%s%s/%sx%d/%dx%dx%d/levels%d/%s/%s/address%d%d%d/%s%s%s%s", kOps[c.op], c.sparse ? "+resident" : "", format, c.channels, c.w, c.h, c.d,
           c.levels, c.filter ? "linear" : "point", c.normalized ? "normalized" : "texels", c.address[0], c.address[1], c.address[2],
           c.mip_filter ? "miplinear" : "mippoint", c.srgb ? "/srgb" : "", c.resource == 3 ? "/pitch" : c.resource == 2 ? "/memory" : c.resource == 1 ? "/mipmap" : "/array",
           c.types ? "/types" : c.seamless ? "/seamless" : "");
}

inline Case make_case(int number) {
  Draw r{0x7E57ull * 1000003ull + (uint64_t)number};
  Case c = Case();
  c.levels = 1, c.high = 15;
  for (int& a : c.address) a = r.below(4);
  c.normalized = r.below(2);

  if (number < kRandom) { // every read, format, address mode and filter
    c.op = number % OPS;
    const Format& f = kFormats[r.below(12)];
    static const int counts[] = {1, 2, 4}, wide[] = {1, 2, 3, 7, 16, 33, 100}, high[] = {1, 2, 5, 8, 31}, deep[] = {1, 2, 3, 6};
    c.kind = f.kind, c.bits = f.bits, c.read = f.read, c.channels = r.of(counts), c.number = f.kind == 2 || f.read;
    c.filter = c.number && r.below(2), c.mip_filter = r.below(2);
    c.w = r.of(wide), c.h = r.of(high), c.d = r.of(deep);
    const int dims = dimensions(c.op);
    if (dims == 1) c.h = 0;
    if (dims != 3 && !layers(c.op)) c.d = 0;
    if (cubes(c.op)) c.h = c.w = c.w == 100 ? 12 : c.w, c.d = 6 * (layers(c.op) ? r.in(1, 3) : 1), c.seamless = r.below(3) > 0;
    c.flags = (layers(c.op) ? cudaArrayLayered : 0) | (c.op == GATHER ? cudaArrayTextureGather : 0) | (cubes(c.op) ? cudaArrayCubemap : 0);
    if (c.op == FETCH1D) {
      c.resource = 2, c.w = r.in(1, 300), c.filter = 0;
    } else if ((c.op >= L1D && c.op != CUBE && c.op != CUBEL) || (c.op != GATHER && r.below(6) == 0)) {
      c.resource = 1;
      int most = 1;
      for (int s = c.w > c.h ? c.w : c.h, t = dims == 3 && c.d > s ? c.d : s; t > 1; t >>= 1) most++;
      c.levels = r.in(1, most);
    } else if (c.op == T2D && r.below(3) == 0) {
      c.resource = 3;
    }
    c.srgb = r.below(6) == 0;
    static const float border[] = {0, 1, 0.3f, -0.7f, 5, -300, 1e6f, 1e-3f, 0.5f}, bias[] = {0, 0, 0.37f, -1.2f, 0.004f}, low[] = {0, 0, 0.7f}, top[] = {15, 15, 1.6f};
    for (float& b : c.border) b = r.of(border);
    c.bias = r.of(bias), c.low = r.of(low), c.high = r.of(top);
    c.sparse = has_sparse(c.op) && r.below(4) == 0;
    texels_of(c, r, false);
    if (c.resource == 3) { // rows of 256 bytes and more
      const int row = c.w * c.channels * c.bits / 8;
      c.pitch = (row + 255) / 256 * 256;
      std::vector<unsigned char> t((size_t)c.pitch * c.h, 0xEE);
      for (int y = 0; y < c.h; y++) memcpy(&t[(size_t)y * c.pitch], &c.texels[(size_t)y * row], row);
      c.texels.swap(t);
    }
    const bool share = c.normalized || c.levels > 1, cube = cubes(c.op);
    for (int i = 0; i < kQueries; i++) {
      Query q = Query();
      q.x = place_of(r, c.w, share), q.y = place_of(r, c.h ? c.h : 1, share), q.z = place_of(r, c.d ? c.d : 1, share);
      if (cube) { // a direction; every third lies on an edge or a corner
        float v[3];
        for (float& a : v) a = r.below(40) ? r.span(-1, 1) : place_of(r, 1, true);
        if (i % 3 == 0) v[r.below(3)] = 1, v[r.below(3)] = -1;
        q.x = v[0], q.y = v[1], q.z = v[2];
      }
      q.layer = c.op == FETCH1D ? r.in(-3, c.w + 3) : c.op == GATHER ? r.below(4) : r.in(-2, c.d / (cube ? 6 : 1) + 2);
      static const uint32_t odd[] = {0x7FC00000u, 0x7F800000u, 0xFF800000u, 0x000116C2u, 0x80000000u};
      q.level = r.below(24) ? r.span(-2, c.levels + 2) : from_bits(r.of(odd));
      for (float* v : {q.dx, q.dy})
        for (int k = 0; k < 3; k++) v[k] = r.below(16) ? r.number(-9, 0) : r.below(4) ? 0 : from_bits(r.of(odd));
      c.queries.push_back(q);
    }
    describe(c, f.name);
    return c;
  }
  number -= kRandom;
  if (number < kThresholds) { // coordinates a few ulps around the places where the result changes
    static const int sizes[] = {1, 2, 3, 5, 7, 100, 255, 1000, 1024, 4095, 8192, 8193, 10000, 16383, 16384, 12345};
    c.op = T2D, c.kind = 2, c.bits = 32, c.channels = 1, c.number = 1;
    c.w = sizes[number % 16], c.h = 1, c.filter = number / 16 % 2, c.normalized = number / 32 % 2, c.address[1] = 1;
    const int modes[] = {0, 1, 2}, raw[] = {1, 3, 1};
    c.address[0] = c.normalized ? modes[number / 64] : raw[number / 64];
    for (int i = 0; i < c.w; i++) {
      const float v = (float)(i + 1);
      for (int b = 0; b < 4; b++) c.texels.push_back(((const unsigned char*)&v)[b]);
    }
    while (c.queries.size() < 4 * kQueries) {
      const int k = c.filter ? r.in(-300, c.w * 256 + 300) : 0;
      float v = c.filter ? (float)(2 * k + 257) / 512 : (float)r.in(-3, c.w + 3);
      if (c.normalized) v /= (float)c.w;
      uint32_t u;
      memcpy(&u, &v, 4);
      Query q = Query();
      q.x = from_bits(u + (uint32_t)r.in(-9, 9)), q.y = 0.5f;
      if (u << 1 < 64) q.x = v;
      c.queries.push_back(q);
    }
    describe(c, "f32");
    return c;
  }
  number -= kThresholds;
  if (number < kSpecial) { // NaNs, infinities, zeros, subnormals and the largest numbers, alone and blended
    c.op = number % 3 == 2 ? GATHER : T2D, c.kind = 2, c.bits = number / 3 % 2 ? 16 : 32, c.channels = 4, c.number = 1;
    c.flags = c.op == GATHER ? cudaArrayTextureGather : 0;
    c.w = c.h = 16, c.filter = number % 3 != 0;
    static const uint32_t border[] = {0x7FC00000u, 0x7F800000u, 0xFF800000u, 0x000116C2u, 0x80000000u, 0x7F7FFFFFu, 0x477FF000u, 0x33000001u};
    for (float& b : c.border) b = from_bits(r.of(border));
    texels_of(c, r, true);
    for (int i = 0; i < 4 * kQueries; i++) {
      Query q = Query();
      // eighths, so that many weights are zero or small
      const int eighth = r.in(-8, 17 * 8), more = r.below(4) ? 0 : r.in(0, 31);
      q.x = (float)(eighth * 32 + more) / 256, q.y = (float)r.in(-8, 17 * 8) / 8, q.layer = r.below(4);
      if (c.normalized) q.x /= 16, q.y /= 16;
      c.queries.push_back(q);
    }
    describe(c, c.bits == 16 ? "f16 special" : "f32 special");
    return c;
  }
  number -= kSpecial;
  if (number < kTyped) { // all types of a result
    const Format& f = kFormats[number % 12];
    c.op = T2D, c.types = 1, c.kind = f.kind, c.bits = f.bits, c.read = f.read, c.number = f.kind == 2 || f.read, c.channels = number / 12 ? 2 : 4, c.w = c.h = 8;
    texels_of(c, r, false);
    for (int i = 0; i < 64; i++) {
      Query q = Query();
      q.x = (float)(i % 8) + 0.5f, q.y = (float)(i / 8) + 0.5f;
      if (c.normalized) q.x /= 8, q.y /= 8;
      c.queries.push_back(q);
    }
    describe(c, f.name);
    return c;
  }
  number -= kTyped;
  if (number >= kRefused) { // what the last digits depend on
    number -= kRefused;
    c.number = 1, c.filter = 1, c.normalized = 1, c.mip_filter = 1;
    for (int& a : c.address) a = 1;
    const char* name = "f32 fine";
    if (number < 96) { // groups of texels whose exponents are far apart, in volumes and between levels
      static const int ops[] = {T3D, L3D, L2D, LCUBE};
      const int format = number / 4 % 3;
      c.op = ops[number % 4], c.w = c.h = c.d = 8;
      if (c.op == L2D) c.d = 0;
      if (c.op == LCUBE) c.d = 6, c.flags = cudaArrayCubemap, c.seamless = 1;
      if (c.op != T3D) c.resource = 1, c.levels = 4;
      c.kind = format == 2 ? 1 : 2, c.bits = format == 0 ? 32 : format == 1 ? 16 : 8, c.channels = 4, c.read = format == 2, c.srgb = format == 2;
      const int far = number / 12 % 2 ? 24 : 5;
      texels_of(c, r, false, -far, far);
      if (format == 2)
        for (unsigned char& t : c.texels) t = (unsigned char)(t >> number / 12 % 4); // small codes too
      name = format == 0 ? "f32 fine" : format == 1 ? "f16 fine" : "srgb fine";
    } else { // derivatives, on levels that show their number
      static const int ops[] = {G2D, G3D, GCUBE}, sizes[] = {3, 5, 33, 64, 100, 255, 700, 1021}, small[] = {1, 5, 7, 16, 31, 40, 64, 64};
      number -= 96;
      c.op = ops[number % 3], c.kind = 2, c.bits = 32, c.channels = 1, c.resource = 1;
      const int a = number / 3 % 8, b = r.below(8);
      if (c.op == G2D) c.w = sizes[a], c.h = sizes[b];
      if (c.op == G3D) c.w = small[a], c.h = small[b], c.d = small[r.below(8)];
      if (c.op == GCUBE) c.w = c.h = small[a], c.d = 6, c.flags = cudaArrayCubemap;
      int most = c.w > c.h ? c.w : c.h;
      if (c.op == G3D && c.d > most) most = c.d;
      for (; most; most >>= 1) c.levels++;
      c.levels--;
      if (c.op == GCUBE && number / 24 % 2) c.bias = -2; // the way to the opposite face is over all levels
      for (int l = 0; l < c.levels; l++)
        for (int i = 0; i < side(c.w, l) * side(c.h, l) * (stacked(c) ? c.d : side(c.d, l)); i++) {
          const float v = (float)(l * 256);
          for (int k = 0; k < 4; k++) c.texels.push_back(((const unsigned char*)&v)[k]);
        }
    }
    const bool cube = cubes(c.op);
    for (int i = 0; i < 4 * kQueries; i++) {
      Query q = Query();
      q.x = r.unit(), q.y = r.unit(), q.z = r.unit(), q.level = r.span(0, 3);
      if (cube) q.x = r.span(-1, 1), q.y = r.span(-1, 1), q.z = r.span(-1, 1);
      const int small = r.in(-10, 0);
      for (float* v : {q.dx, q.dy})
        for (int k = 0; k < 3; k++) v[k] = r.number(small, cube ? 1 : 0);
      c.queries.push_back(q);
    }
    describe(c, name);
    return c;
  }
  // what cudaCreateTextureObject refuses
  c.op = T2D, c.kind = 1, c.bits = 8, c.channels = 1, c.w = c.h = 4;
  const char* name = "u8";
  switch (number) {
    case 0: c.filter = 1; break;                                  // a filter over integers
    case 1: c.bits = 32, c.read = 1, name = "u32"; break;         // 32-bit integers as fractions
    case 2: c.kind = 2, c.bits = 32, c.read = 1, name = "f32"; break;
    case 3: c.kind = 2, c.bits = 16, c.read = 1, name = "f16"; break;
    case 4: c.address[1] = 9; break;
    case 5: c.filter = 9; break;
    case 6: c.mip_filter = 9; break;
    default: c.resource = 3, c.pitch = 100; break;                // a pitch that is no multiple of the alignment
  }
  texels_of(c, r, false);
  if (c.resource == 3) c.texels.resize(400);
  describe(c, name);
  return c;
}

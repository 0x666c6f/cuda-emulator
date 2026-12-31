// SPDX-License-Identifier: Apache-2.0
// Check all register group widths, including dissimilar source and destination types.
constexpr U moves_count = 57;

__device__ void moves(const Input& t, L* dst) {
  const L x = t.x, y = t.y;
  const U a = U(x), b = U(y), c = t.z, d = U(x >> 32);
  const H u = H(a), v = H(b);
  const float f = raw<float>(a), g = raw<float>(b);
  const double j = raw<double>(x), k = raw<double>(y);
  const U toggle = c & 1;
  U out, i = 0;
  L wide;
  H part;
  float fp;
  double dp;
#define TAKE(op, val, kind, src) do { \
  asm volatile(op " %0,%1;" : "=" kind(val) : kind(src)); dst[i++] = val; \
} while (false)
  TAKE("mov.u16", part, "h", u);
  TAKE("mov.s16", part, "h", v);
  TAKE("mov.b16", part, "h", u);
  TAKE("mov.u32", out, "r", a);
  TAKE("mov.s32", out, "r", b);
  TAKE("mov.b32", out, "r", c);
  TAKE("mov.u64", wide, "l", x);
  TAKE("mov.s64", wide, "l", y);
  TAKE("mov.b64", wide, "l", x);
#undef TAKE
  asm volatile("mov.f32 %0,%1;" : "=f"(fp) : "f"(f));
  dst[i++] = raw<U>(fp);
  asm volatile("mov.f64 %0,%1;" : "=d"(dp) : "d"(k));
  dst[i++] = raw<L>(dp);
  asm volatile("mov.b32 %0,%1;" : "=f"(fp) : "r"(a));
  dst[i++] = raw<U>(fp);
  asm volatile("mov.b32 %0,%1;" : "=r"(out) : "f"(g));
  dst[i++] = out;
  asm volatile("mov.b64 %0,%1;" : "=d"(dp) : "l"(y));
  dst[i++] = raw<L>(dp);
  asm volatile("mov.b64 %0,%1;" : "=l"(wide) : "d"(j));
  dst[i++] = wide;
  asm volatile("{ .reg .b8 byte0,byte1; mov.b16 {byte0,byte1},%1; mov.b16 %0,{byte1,byte0}; }"
               : "=h"(part) : "h"(u));
  dst[i++] = part;
  asm volatile("{ .reg .b8 r<4>; mov.b32 {r0,r1,r2,r3},%1; mov.b32 %0,{r3,r1,r0,r2}; }"
               : "=r"(out) : "r"(b));
  dst[i++] = out;
  asm volatile("{ .reg .b8 v; mov.b32 {_,_,v,_},%1; mov.b16 %0,{v,0}; }"
               : "=h"(part) : "r"(c));
  dst[i++] = part;
  asm volatile("mov.b32 %0,{%1,%2};" : "=r"(out) : "h"(u), "h"(v));
  dst[i++] = out;
  asm volatile("mov.b32 %0,{0,%1};" : "=f"(fp) : "h"(v));
  dst[i++] = raw<U>(fp);
  asm volatile("mov.b32 {%0,_},%1;" : "=h"(part) : "f"(g));
  dst[i++] = part;
  asm volatile("mov.b32 {_,%0},%1;" : "=h"(part) : "r"(c));
  dst[i++] = part;
  asm volatile("{ .reg .b16 h<4>; mov.b64 {h0,h1,h2,h3},%1; mov.b64 %0,{h1,h0,h3,h2}; }"
               : "=l"(wide) : "d"(j));
  dst[i++] = wide;
  asm volatile("mov.b64 %0,{%1,%2};" : "=d"(dp) : "f"(f), "f"(g));
  dst[i++] = raw<L>(dp);
  asm volatile("mov.b64 %0,{%1,%2};" : "=l"(wide) : "r"(b), "r"(c));
  dst[i++] = wide;
  U lo, hi;
  asm volatile("mov.b64 {%0,%1},%2;" : "=r"(lo), "=r"(hi) : "d"(j));
  dst[i++] = lo;
  dst[i++] = hi;
  asm volatile("mov.b64 {%0,%1},%2;" : "=f"(fp), "=r"(hi) : "l"(y));
  dst[i++] = raw<U>(fp);
  dst[i++] = hi;
  using Q = unsigned __int128;
  Q ab, cd;
  asm volatile("mov.b128 %0,{%1,%2,%3,%4};" : "=q"(ab) : "r"(a), "r"(b), "r"(c), "r"(d));
  asm volatile("mov.b128 %0,%1;" : "=q"(cd) : "q"(ab));
  L bottom, top;
  asm volatile("mov.b128 {%0,%1},%2;" : "=l"(bottom), "=l"(top) : "q"(cd));
  dst[i++] = bottom;
  dst[i++] = top;
  asm volatile("mov.b128 %0,{%1,%2};" : "=q"(ab) : "l"(y), "l"(x));
  asm volatile("mov.b128 {%0,_,%1,_},%2;" : "=r"(lo), "=f"(fp) : "q"(ab));
  dst[i++] = lo;
  dst[i++] = raw<U>(fp);
  asm volatile("mov.b128 {_,%0},%1;" : "=d"(dp) : "q"(ab));
  dst[i++] = raw<L>(dp);
  asm volatile("mov.b32 %0,0f80000000;" : "=f"(fp));
  dst[i++] = raw<U>(fp);
  asm volatile("mov.b64 %0,0d7ff0000000000001;" : "=l"(wide));
  dst[i++] = wide;
  asm volatile("mov.b32 %0,%1;" : "=r"(out) : "n"(0x1870a21));
  dst[i++] = out;
  asm volatile("mov.u32 %0,0xffffffff;" : "=r"(out));
  dst[i++] = out;
  asm volatile("mov.s32 %0,-43;" : "=r"(out));
  dst[i++] = out;
  asm volatile("{ .reg .pred p, q; setp.eq.u32 p,%1,0; mov.pred q,!p; selp.b32 %0,1,0,q; }"
               : "=r"(out) : "r"(toggle));
  dst[i++] = out;
  asm volatile("{ .reg .pred p; mov.pred p,1; selp.b32 %0,%1,%2,p; }"
               : "=r"(out) : "r"(b), "r"(a));
  dst[i++] = out;
#define SELECT(op, val, kind, first, second) \
  asm volatile("{ .reg .pred p; setp.eq.u32 p,%3,0; " op " %0,%1,%2,!p; }" \
               : "=" kind(val) : kind(first), kind(second), "r"(toggle))
  SELECT("selp.s16", part, "h", u, v);
  dst[i++] = part;
  SELECT("selp.u16", part, "h", v, u);
  dst[i++] = part;
  SELECT("selp.b16", part, "h", u, v);
  dst[i++] = part;
  SELECT("selp.s32", out, "r", a, b);
  dst[i++] = out;
  SELECT("selp.u32", out, "r", b, a);
  dst[i++] = out;
  SELECT("selp.b32", fp, "f", f, g);
  dst[i++] = raw<U>(fp);
  SELECT("selp.s64", wide, "l", x, y);
  dst[i++] = wide;
  SELECT("selp.u64", wide, "l", y, x);
  dst[i++] = wide;
  SELECT("selp.b64", dp, "d", j, k);
  dst[i++] = raw<L>(dp);
  SELECT("selp.f32", fp, "f", g, f);
  dst[i++] = raw<U>(fp);
  SELECT("selp.f64", dp, "d", k, j);
  dst[i++] = raw<L>(dp);
#undef SELECT
  asm volatile("{ .reg .pred %%p; setp.hs.u32 _|%%p,%1,%2; selp.b32 %0,1,0,%%p; }"
               : "=r"(out) : "r"(a), "r"(b));
  dst[i++] = out;
  asm volatile("{ .reg .pred p; setp.lt.s32 p|_,%1,%2; selp.b32 %0,1,0,p; }"
               : "=r"(out) : "r"(a), "r"(b));
  dst[i++] = out;
  asm volatile("mov.b64 %0,{%1,%1};" : "=l"(wide) : "r"(a));
  dst[i++] = wide;
  asm volatile("{ .reg .b8 h; mov.b16 {_,h},%1; mov.b16 %0,{0,h}; }" : "=h"(part) : "h"(v));
  dst[i++] = part;
  dst[i] = i + 1;
}

// Checks for opt-in cuda_intrinsics.h helpers and shared_offset / shared_ptr.
#define CUDA_EMU_SYNCWARP_MASK
#define CUDA_EMU_SHFL_SYNC4
#include "api.h"
#include "cuda_intrinsics.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096 + 128];

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    fprintf(stderr, "intrinsics: %s\n", what);
    ++failures;
  }
}

void test_values() {
  emu::shared_region(shared, sizeof shared);

  // Vectors & bit casts
  const int2 i2 = make_int2(-3, 7);
  const int4 i4 = make_int4(1, -2, 3, -4);
  const uint3 u3 = make_uint3(5u, 6u, 7u);
  const uint4 u4 = make_uint4(8u, 9u, 10u, 11u);
  const float4 f4 = make_float4(1.0f, -2.0f, 3.5f, 0.25f);
  expect(i2.x == -3 && i2.y == 7, "make_int2");
  expect(i4.x == 1 && i4.y == -2 && i4.z == 3 && i4.w == -4, "make_int4");
  expect(u3.x == 5u && u3.y == 6u && u3.z == 7u, "make_uint3");
  expect(u4.x == 8u && u4.y == 9u && u4.z == 10u && u4.w == 11u, "make_uint4");
  expect(f4.x == 1.0f && f4.y == -2.0f && f4.z == 3.5f && f4.w == 0.25f, "make_float4");
  expect(__int_as_float(__float_as_int(-0.0f)) == -0.0f, "float/int cast -0");
  expect(__float_as_int(-1.5f) == static_cast<int>(0xBFC00000u), "float_as_int -1.5");
  expect(__double_as_longlong(__longlong_as_double(static_cast<long long>(0x7FF8000012345678ull))) ==
             static_cast<long long>(0x7FF8000012345678ull),
         "double/longlong payload");

  // dp4a variants
  expect(__dp4a(static_cast<int>(0xFE01FF02u), static_cast<int>(0x03FD04FBu), 10) ==
             (-2 * 3 + 1 * -3 + -1 * 4 + 2 * -5 + 10),
         "__dp4a signed");
  expect(__dp4a(0xFF010203u, 0x02030405u, 7u) == (255u * 2u + 1u * 3u + 2u * 4u + 3u * 5u + 7u), "__dp4a unsigned");
  expect(emu::dp4a_u8s8(0xFF000102u, 0xFE0102FFu, 0) == (255 * -2 + 0 * 1 + 1 * 2 + 2 * -1), "dp4a_u8s8");
  expect(emu::dp4a_s8u8(0xFF000102u, 0xFE0102FFu, 0) == (-1 * 254 + 0 * 1 + 1 * 2 + 2 * 255), "dp4a_s8u8");

  // Byte SIMD
  expect(__vsub4(0x000102FFu, 0x01010101u) == 0xFF0001FEu, "__vsub4 wraps per byte");
  expect(__vadd4(0xFF0180FFu, 0x01FF8002u) == 0x00000001u, "__vadd4 wraps per byte");
  expect(__vabsdiffu4(0xFF007F10u, 0x00FF8010u) == 0xFFFF0100u, "__vabsdiffu4");

  // Funnel shifts incl. shift 0, 32, 33
  expect(__funnelshift_r(0x11223344u, 0xAABBCCDDu, 0u) == 0x11223344u, "fsr 0");
  expect(__funnelshift_r(0x11223344u, 0xAABBCCDDu, 32u) == 0x11223344u, "fsr 32");
  expect(__funnelshift_r(0x11223344u, 0xAABBCCDDu, 8u) == 0xDD112233u, "fsr 8");
  expect(__funnelshift_r(0x11223344u, 0xAABBCCDDu, 33u) == ((0x11223344u >> 1) | (0xAABBCCDDu << 31)), "fsr 33");
  expect(__funnelshift_l(0x11223344u, 0xAABBCCDDu, 0u) == 0xAABBCCDDu, "fsl 0");
  expect(__funnelshift_l(0x11223344u, 0xAABBCCDDu, 32u) == 0xAABBCCDDu, "fsl 32");
  expect(__funnelshift_l(0x11223344u, 0xAABBCCDDu, 8u) == 0xBBCCDD11u, "fsl 8");
  expect(__funnelshift_l(0x11223344u, 0xAABBCCDDu, 33u) == ((0xAABBCCDDu << 1) | (0x11223344u >> 31)), "fsl 33");

  // Bit ops
  expect(__ffs(0) == 0 && __ffs(1) == 1 && __ffs(static_cast<int>(0x80000000u)) == 32, "__ffs");
  expect(__ffsll(0ll) == 0 && __ffsll(1ll) == 1 && __ffsll(1ll << 40) == 41 &&
             __ffsll(static_cast<long long>(1ull << 63)) == 64,
         "__ffsll");
  expect(__clzll(0ll) == 64 && __clzll(1ll) == 63 && __clzll(static_cast<long long>(1ull << 63)) == 0, "__clzll");
  expect(__popcll(0ll) == 0 && __popcll(-1ll) == 64 && __popcll(0x0123456789ABCDEFll) == 32, "__popcll");
  expect(__brev(0x80000001u) == 0x80000001u && __brev(0x0000000Fu) == 0xF0000000u, "__brev");
  expect(__brevll(0x000000000000000Full) == 0xF000000000000000ull, "__brevll");

  // Math RN edge values verified on sm_89
  expect(emu::bits<uint32_t>(__frcp_rn(0.0f)) == 0x7F800000u, "frcp +0");
  expect(emu::bits<uint32_t>(__frcp_rn(-0.0f)) == 0xFF800000u, "frcp -0");
  expect(emu::bits<uint32_t>(__frcp_rn(emu::bits<float>(0x007FFFFFu))) == 0x7E800001u, "frcp max subnormal");
  expect(emu::bits<uint32_t>(__frcp_rn(emu::bits<float>(0x7F7FFFFFu))) == 0x00200000u, "frcp FLT_MAX");
  expect(emu::bits<uint32_t>(__frcp_rn(emu::bits<float>(0x7F800000u))) == 0x00000000u, "frcp +inf");
  expect(emu::bits<uint32_t>(__frcp_rn(emu::bits<float>(0x7FC01234u))) == emu::kNan, "frcp NaN");
  expect(emu::bits<uint32_t>(__fdividef(3.0f, 2.0f)) == 0x3FC00000u, "fdividef");

  expect(emu::bits<uint32_t>(__fsqrt_rn(0.0f)) == 0x00000000u, "fsqrt +0");
  expect(emu::bits<uint32_t>(__fsqrt_rn(-0.0f)) == 0x80000000u, "fsqrt -0");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x00000001u))) == 0x1A3504F3u, "fsqrt min subnormal");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x007FFFFFu))) == 0x1FFFFFFFu, "fsqrt max subnormal");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x00800000u))) == 0x20000000u, "fsqrt min normal");
  expect(emu::bits<uint32_t>(__fsqrt_rn(2.0f)) == 0x3FB504F3u, "fsqrt 2");
  expect(emu::bits<uint32_t>(__fsqrt_rn(3.0f)) == 0x3FDDB3D7u, "fsqrt 3");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x7F7FFFFFu))) == 0x5F7FFFFFu, "fsqrt FLT_MAX");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x7F800000u))) == 0x7F800000u, "fsqrt +inf");
  expect(emu::bits<uint32_t>(__fsqrt_rn(-1.0f)) == emu::kNan, "fsqrt -1");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0x80000001u))) == emu::kNan, "fsqrt -subnormal");
  expect(emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(0xFFC01234u))) == emu::kNan, "fsqrt NaN");

  // Warp collectives, syncwarp(mask), 4-arg shfl, shared_offset/shared_ptr
  int out_redux[8] = {};
  int out_vote[4] = {};
  int out_shfl[2] = {};
  uint32_t off_rt = 0;
  emu::run_grid(1, 32, 128, [&] {
    const int lane = static_cast<int>(threadIdx.x);
    const int sv = (lane == 0) ? -100 : (lane == 31 ? 200 : lane - 15);
    const unsigned int uv = static_cast<unsigned int>(sv);
    out_redux[0] = __reduce_max_sync(0xFFFFFFFFu, sv);
    out_redux[1] = __reduce_min_sync(0xFFFFFFFFu, sv);
    out_redux[2] = __reduce_add_sync(0xFFFFFFFFu, sv);
    out_redux[3] = static_cast<int>(__reduce_max_sync(0xFFFFFFFFu, uv));
    out_redux[4] = static_cast<int>(__reduce_min_sync(0xFFFFFFFFu, uv));
    out_redux[5] = static_cast<int>(__reduce_and_sync(0xFFFFFFFFu, static_cast<unsigned int>(0xFF00u | (lane & 7))));
    out_redux[6] = static_cast<int>(__reduce_or_sync(0xFFFFFFFFu, static_cast<unsigned int>(1u << lane)));
    out_redux[7] = static_cast<int>(__reduce_xor_sync(0xFFFFFFFFu, static_cast<unsigned int>(lane)));
    out_vote[0] = __any_sync(0xFFFFFFFFu, lane == 17);
    out_vote[1] = __any_sync(0xFFFFFFFFu, 0);
    out_vote[2] = __all_sync(0xFFFFFFFFu, lane >= 0);
    out_vote[3] = __all_sync(0xFFFFFFFFu, lane != 31);
    __syncwarp();
    __syncwarp(0xFFFFFFFFu);
    const int s_xor = __shfl_xor_sync(0xFFFFFFFFu, lane, 1, 32);
    const int s_up = __shfl_up_sync(0xFFFFFFFFu, lane, 2u, 32);
    if (lane == 31) {
      out_shfl[0] = s_xor;
      out_shfl[1] = s_up;
    }
    if (lane == 0) {
      void* p = emu::shared_ptr(64u);
      off_rt = emu::shared_offset(p);
    }
  });
  int expected_add = -100 + 200;
  for (int l = 1; l < 31; ++l) expected_add += l - 15;
  expect(out_redux[0] == 200, "redux max s32");
  expect(out_redux[1] == -100, "redux min s32");
  expect(out_redux[2] == expected_add, "redux add s32");
  expect(static_cast<uint32_t>(out_redux[3]) == 0xFFFFFFFFu, "redux max u32");
  expect(static_cast<uint32_t>(out_redux[4]) == 0u, "redux min u32");
  expect(static_cast<uint32_t>(out_redux[5]) == 0xFF00u, "redux and u32");
  expect(static_cast<uint32_t>(out_redux[6]) == 0xFFFFFFFFu, "redux or u32");
  expect(static_cast<uint32_t>(out_redux[7]) == 0u, "redux xor u32");
  expect(out_vote[0] == 1 && out_vote[1] == 0 && out_vote[2] == 1 && out_vote[3] == 0, "any/all sync");
  expect(out_shfl[0] == 30 && out_shfl[1] == 29, "shfl 4-arg");
  expect(off_rt == 64u, "shared_ptr/shared_offset roundtrip");
}

void test_device(const char* path) {
  FILE* fp = fopen(path, "r");
  if (!fp) emu::stop("cannot open sm89_intrinsics.txt");
  int n = 0;
  if (fscanf(fp, "scalar %d", &n) != 1 || n <= 0) emu::stop("bad scalar header");
  int diffs = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t a, b, c, fi, w[14], w_rcp, w_sqrt;
    unsigned long long u;
    if (fscanf(fp, "%x %x %x %llx %x", &a, &b, &c, &u, &fi) != 5) emu::stop("bad scalar row");
    for (int j = 0; j < 14; ++j) if (fscanf(fp, "%x", &w[j]) != 1) emu::stop("bad scalar out");
    if (fscanf(fp, "%x %x", &w_rcp, &w_sqrt) != 2) emu::stop("bad math out");
    const uint32_t g[14] = {
        static_cast<uint32_t>(__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c))),
        static_cast<uint32_t>(emu::dp4a_u8s8(a, b, static_cast<int32_t>(c))),
        static_cast<uint32_t>(emu::dp4a_s8u8(a, b, static_cast<int32_t>(c))),
        __dp4a(a, b, c),
        __vsub4(a, b),
        __vadd4(a, b),
        __vabsdiffu4(a, b),
        __funnelshift_r(a, b, c),
        __funnelshift_l(a, b, c),
        static_cast<uint32_t>(__ffs(static_cast<int>(a))),
        static_cast<uint32_t>(__ffsll(static_cast<long long>(u))),
        static_cast<uint32_t>(__clzll(static_cast<long long>(u))),
        static_cast<uint32_t>(__popcll(static_cast<long long>(u))),
        __brev(a),
    };
    for (int j = 0; j < 14; ++j) diffs += (g[j] != w[j]);
    const float fx = emu::bits<float>(fi);
    diffs += emu::bits<uint32_t>(__frcp_rn(fx)) != w_rcp;
    diffs += emu::bits<uint32_t>(__fsqrt_rn(fx)) != w_sqrt;
  }
  int nr = 0;
  if (fscanf(fp, " redux %d", &nr) != 1 || nr != 32) emu::stop("bad redux header");
  uint32_t rin[32], wred[8], gred[8] = {};
  for (int i = 0; i < 32; ++i) if (fscanf(fp, "%x", &rin[i]) != 1) emu::stop("bad redux in");
  for (int i = 0; i < 8; ++i) if (fscanf(fp, "%x", &wred[i]) != 1) emu::stop("bad redux out");
  fclose(fp);
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, 32, 0, [&] {
    const int l = static_cast<int>(threadIdx.x);
    const int32_t v = static_cast<int32_t>(rin[l]);
    const uint32_t u = rin[l];
    gred[0] = static_cast<uint32_t>(__reduce_max_sync(0xFFFFFFFFu, v));
    gred[1] = static_cast<uint32_t>(__reduce_min_sync(0xFFFFFFFFu, v));
    gred[2] = static_cast<uint32_t>(__reduce_add_sync(0xFFFFFFFFu, v));
    gred[3] = __reduce_max_sync(0xFFFFFFFFu, u);
    gred[4] = __reduce_min_sync(0xFFFFFFFFu, u);
    gred[5] = __reduce_and_sync(0xFFFFFFFFu, u);
    gred[6] = __reduce_or_sync(0xFFFFFFFFu, u);
    gred[7] = __reduce_xor_sync(0xFFFFFFFFu, u);
  });
  for (int i = 0; i < 8; ++i) diffs += (gred[i] != wred[i]);
  printf("intrinsics device: scalar=%d redux=32 diffs=%d\n", n, diffs);
  expect(diffs == 0, "device parity mismatch vs sm_89");
}

void reject_mode(const std::string& mode) {
  emu::shared_region(shared, sizeof shared);
  if (mode == "shared_offset_oob") {
    emu::run_grid(1, 32, 64, [&] {
      if (threadIdx.x == 0) (void)emu::shared_offset(shared + 65);
    });
  } else if (mode == "redux_partial_mask") {
    emu::run_grid(1, 32, 0, [&] { (void)__reduce_max_sync(0xFFFFu, 1); });
  } else if (mode == "syncwarp_partial") {
    emu::run_grid(1, 32, 0, [&] { __syncwarp(0xFFFFu); });
  } else if (mode == "shfl4_width") {
    emu::run_grid(1, 32, 0, [&] { (void)__shfl_xor_sync(0xFFFFFFFFu, 1, 1, 16); });
  } else {
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    exit(2);
  }
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  const std::string mode = argc > 1 ? argv[1] : "values";
  if (mode == "values") test_values();
  else if (mode == "device" && argc == 3) test_device(argv[2]);
  else reject_mode(mode);
  return failures ? 1 : 0;
}

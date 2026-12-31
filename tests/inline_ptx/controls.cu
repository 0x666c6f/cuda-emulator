// SPDX-License-Identifier: Apache-2.0
// Emulator-side controls. Some statements are deliberately invalid PTX.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cuda_builtins.h"
#include "ptx_traps.h"

using U = uint32_t;
using H = uint16_t;
using L = uint64_t;
alignas(32) static U data[8] = {0x11223344u, 0x55667788u};
alignas(128) thread_local U shared_words[128 + 4096 / sizeof(U)];

static U* forbidden() {
  // A trap in the second instruction must precede even operand evaluation.
  std::_Exit(71);
}

#define MODE(x) (strcmp(mode, x) == 0)
#define CONVERT(x, v) asm("cvt.u32." "u16 %0,%1;" : "=r"(x) : "h"(v))

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  if (MODE("plain")) asm("unimplemented.plain %0;" :: "l"(forbidden()));
  if (MODE("volatile")) asm volatile("unimplemented.volatile;");
  if (MODE("gnu")) __asm__("unimplemented.gnu;");
  // Even an unused operand must not run when the instruction has no
  // translation. Each spelling has a distinct diagnostic.
  if (MODE("alias0")) asm("unsupported.keyword0;" :: "l"(forbidden()));
  if (MODE("alias1")) asm volatile("unsupported.keyword1;" :: "l"(forbidden()));
  if (MODE("alias2")) asm __volatile("unsupported.keyword2;" :: "l"(forbidden()));
  if (MODE("alias3")) asm __volatile__("unsupported.keyword3;" :: "l"(forbidden()));
  if (MODE("alias4")) __asm("unsupported.keyword4;" :: "l"(forbidden()));
  if (MODE("alias5")) __asm volatile("unsupported.keyword5;" :: "l"(forbidden()));
  if (MODE("alias6")) __asm __volatile("unsupported.keyword6;" :: "l"(forbidden()));
  if (MODE("alias7")) __asm __volatile__("unsupported.keyword7;" :: "l"(forbidden()));
  if (MODE("alias8")) __asm__("unsupported.keyword8;" :: "l"(forbidden()));
  if (MODE("alias9")) __asm__ volatile("unsupported.keyword9;" :: "l"(forbidden()));
  if (MODE("alias10")) __asm__ __volatile("unsupported.keyword10;" :: "l"(forbidden()));
  if (MODE("alias11")) __asm__ __volatile__("unsupported.keyword11;" :: "l"(forbidden()));
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  const auto* literal = R"tag(
cuda_emu_ptx_translation_required
cuda_emu_ptx_asm volatile("bad;");
)tag";
  if (!strstr(literal, "volatile")) return 3;
  U out = 0;
  if (MODE("partial"))
    asm volatile("ld.global.u32 %0,[%1]; unknown.last %0;" : "=r"(out) : "l"(forbidden()));
  if (MODE("predicate")) asm("@!p mov.b32 %0,0;" : "=r"(out));
  if (MODE("read")) asm("add.rn.bf16x2 %0,%0,%0;" : "=r"(out));
  if (MODE("write")) asm("add.rn.bf16x2 %0,%0,%0;" :: "r"(out));
  if (MODE("unset")) asm("griddepcontrol.wait;" : "+r"(out));
  if (MODE("wrong")) asm("cvt.u32.u16 %0,%1;" : "=r"(out) : "f"(float(out)));
  if (MODE("local")) asm("{.reg .b16 t; cvt.u32.u16 %0,t;}" : "=r"(out));
  if (MODE("vector")) asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%0},[%1];" : "=r"(out) : "r"(out));
  if (MODE("policy")) {
    L hint;
    asm("createpolicy.fractional.L2::evict_last.b64 %0,1.5;" : "=l"(hint));
  }
  if (MODE("suffix")) asm("cvt.rn.f16x2.f32.extra %0,%1,%1;" : "=r"(out) : "f"(0.f));
  if (MODE("width")) asm("cp.async.cg.shared.global [%0],[%1],8;" :: "r"(out), "l"(data));
  if (MODE("wait")) asm("cp.async.wait_group %0;" : : "r"(k));
  if (MODE("ok")) {
    volatile H value = 0xffff;
    U x[] = {0, 0, 0x3f803f80, 0};
    int i = 0, j = 0;
    H cuda_emu_ptx_1 = value;
    if (value) CONVERT(x[i++], (++j, cuda_emu_ptx_1)); else return 4;
    __asm__ __volatile__(R"ptx(cvt.u32.u16 %0,%1; // comment with ; and )
)ptx" : "=r"(x[i++]) : "h"(H(1'234)) : "memory");
    asm volatile("add.rn.bf16x2 %0,%1,%0;" : "+r"(x[i++]) : "r"(x[2]));
    asm("{ .reg .b16 a; cvt.rn.satfinite.e4m3x2.f32 a,%2,%1; /* ; */ cvt.u32.u16 %0,a; }"
        : "=r"(x[i++]) : "f"(-1.f), "f"(1.f));
    if (i != 4 || j != 1 || x[0] != 65535 || x[1] != 1234 || x[2] != 0x40004000 || x[3] != 0x38b8) return 5;
    return 0;
  }
  emu::shared_region(shared_words, sizeof shared_words);
  emu::run_grid(1, 32, 512, [&] {
    const U t = threadIdx.x;
    const U a = U(__cvta_generic_to_shared(shared_words + 4 * t));
    if (MODE("nc")) asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b32 %0,[%1];" : "=r"(out) : "l"(data));
    if (MODE("align")) asm volatile("ld.global.u32 %0,[%1];" : "=r"(out) : "l"(L(uintptr_t(data)) + 1));
    if (MODE("null")) asm volatile("ld.global.u32 %0,[%1];" : "=r"(out) : "l"(L(0)));
    if (MODE("shared-load")) asm volatile("ld.global.u32 %0,[%1];" : "=r"(out) : "l"(shared_words));
    if (MODE("shared-source")) asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(a), "l"(shared_words + 8));
    if (MODE("hint"))
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;" :: "r"(a), "l"(data), "l"(L(0)));
    if (MODE("count")) asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"(a), "l"(data), "r"(17u));
    if (MODE("dst")) asm volatile("cp.async.ca.shared.global [%0],[%1],4;" :: "r"(a+512), "l"(data));
    if (MODE("src")) asm volatile("cp.async.ca.shared.global [%0],[%1],8;" :: "r"(a), "l"(L(0)));
    if (MODE("misaligned")) asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(a), "l"(data+1));
    if (MODE("warp")) {
      asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"(a), "l"(data), "r"(5u));
      asm volatile("cp.async.commit_group;");
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      U lo, hi;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                   : "=r"(lo), "=r"(hi) : "r"(t < 16 ? a : 0u));
      const U expected[] = {0x11223344, 0x88, 0, 0};
      if (lo != expected[t % 4] || hi != lo) std::_Exit(6);
    }
  });
  if (MODE("warp")) return 0;
#endif
  return 7;
}

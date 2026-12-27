/* screen.cpp: Sparkplug's k13_screen.cu, with head_rescore.cuh, on the CPU, and a log of what it launches.
 *
 * The object defines spk_head_q2_screen and needs nothing of launch.cpp. K13_SOURCE is the consumer's file; next to it
 * lies the consumer's head_rescore.cuh with its two <<<...>>> written as spk_launch (check.py, CHEVRONS).
 *
 * Shared primitives come from the core. short2 and make_short2, which no core header has yet, are the fixture's own.
 * SPK_L2_HINTS=0 is the consumer's switch for plain __ldg loads. With 1 the loads are inline PTX, and the core stops. */
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_AND_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#ifndef SPK_L2_HINTS
#define SPK_L2_HINTS 0
#endif
#include <cstddef>
#include <type_traits>

#include <cuda_emu.h> /* the adapter's */

#include "fsub_rn.h"
#include "screen_log.h"

/* As CUDA's vector_types.h declares it: two shorts, x first, aligned to 4. */
struct alignas(4) short2 {
  short x, y;
};
static inline short2 make_short2(short x, short y) { return {x, y}; }
static_assert(sizeof(short2) == 4 && alignof(short2) == 4 && offsetof(short2, x) == 0 && offsetof(short2, y) == 2);
static_assert(std::is_trivial<short2>::value && std::is_standard_layout<short2>::value);

ScreenLog screen_log;

namespace {

alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* the kernels' extern __shared__ */

uint32_t letter(const void* kernel);

/* The adapter's launch, with a note. k_rescore_mma is withheld: what the device's tensor core rounds is not shown to be
 * what the emulator does. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (screen_log.n == 4 || grid.z != 1 || block.y != 1 || block.z != 1) emu::stop("k13_screen_rows: not a launch of the screen");
  const uint32_t name = letter((const void*)kernel);
  const uint32_t words[5] = {name, grid.x, grid.y, block.x, (uint32_t)smem};
  memcpy(screen_log.launch[screen_log.n++], words, sizeof words);
  if (name != 'm') emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}

}  // namespace

#undef spk_launch
#define spk_launch observed_launch

#include K13_SOURCE

namespace {

uint32_t letter(const void* k) {
  const void* few[] = {(const void*)k_head_screen<1>, (const void*)k_head_screen<2>, (const void*)k_head_screen<3>,
                       (const void*)k_head_screen<4>};
  for (const void* f : few)
    if (k == f) return 'S';
  return k == (const void*)k_head_collect  ? 'C'
         : k == (const void*)k_head_order  ? 'O'
         : k == (const void*)k_rescore_u4  ? 'U'
         : k == (const void*)k_rescore_mma ? 'm'
                                           : 'R'; /* k_head_screen_rows */
}

}  // namespace

void screen_shared() { emu::shared_region(xs, sizeof xs); }

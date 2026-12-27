/* kernel.inc: one kernel file of the consumer, ROUTE_SOURCE, behind launches.h. The merged wrappers include it as their
 * source: tests/k03_primitives/kernel.cpp (K03, K04), tests/k13_l1_route/head.cpp and tests/k13_screen_rows/screen.cpp.
 *
 * ROUTE_MMA: the text of k03_linear.cu's one u4 x s4 `mma` statement is, in a temporary copy, a call of route_mma
 * (check.py, MMA). All other inline PTX still ends the process. */
#include "launches.h"

#ifndef ROUTE_KERNELS
#define ROUTE_KERNELS "" /* linked and never launched */
#endif
#ifdef REGION
#define ROUTE_REGION REGION
#else
#define ROUTE_REGION nullptr
#endif

#undef spk_launch
#define spk_launch(...) route_launch(ROUTE_KERNELS, ROUTE_REGION, #__VA_ARGS__, __VA_ARGS__)
#define spk_launch_alone spk_launch

#ifdef ROUTE_MMA
#include "../k03_int_mma/int_mma.h"
static inline void route_mma(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  route_log.mma_lanes++;
  k03_int_mma::mma<4>(d, a0, a1, a2, a3, b0, b1);
}
#endif

#include ROUTE_SOURCE

/* head.cpp: Sparkplug's k13_head.cu, unchanged. K03 is not here: a call that gets to spk_linear_launch ends the process.
 * -DK13_LINK_GATE leaves that refusal out, and the link has to name it. */
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#include <cuda_emu.h> /* the adapter's */

#include "api.h"

#include K13_HEAD_SOURCE

#ifndef K13_LINK_GATE
SpkStatus spk_linear_launch(SpkRt*, const SpkLinearArgs*, const char*, bool, bool) {
  fprintf(stderr, "k13_l1_route: REFUSED: spk_linear_launch (K03) is not linked\n");
  exit(5);
}
#endif

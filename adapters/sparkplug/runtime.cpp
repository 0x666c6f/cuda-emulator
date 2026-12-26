/* The Sparkplug hosttest runtime shim. */
#include <stdarg.h>

#include "cuda_emu.h"

namespace emu {

SpkRt* runtime(int sms) {
  SpkRt* rt = new SpkRt();
  rt->sm_count = sms;
  rt->expert_next = calloc(4, SPK_EXPERT_NEXT_BYTES);
  return rt;
}

}  // namespace emu

SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  va_list v;
  va_start(v, fmt);
  if (rt) vsnprintf(rt->err, sizeof rt->err, fmt, v);
  va_end(v);
  return st;
}

SpkStatus spk_launched(SpkRt*, const char*) { return SPK_OK; }

extern "C" SpkRt* emu_runtime(int sms) { return emu::runtime(sms); }
extern "C" const char* emu_last_error(const SpkRt* rt) { return rt->err; }

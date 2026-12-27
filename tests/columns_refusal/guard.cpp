// SPDX-License-Identifier: Apache-2.0
#include <stdarg.h>
#include <stdio.h>

#include "rt_internal.h"
#include "sparkplug_columns.h"
#include "guards.inc"

static SpkRt runtime;
static unsigned calls;
static bool weaken;

extern "C" SpkRt* reset_guard(bool mutant) {
  calls = 0;
  weaken = mutant;
  runtime.err[0] = '\0';
  return &runtime;
}

extern "C" unsigned guard_calls() { return calls; }
extern "C" const char* guard_error() { return runtime.err; }

extern "C" SpkStatus spk_rt_w2_columns(SpkRt* rt, const SpkWeight* w, void* image,
                                       uint64_t room, SpkColumnsStats* out) {
  ++calls;
  return (weaken ? weak_guard : normal_guard)(rt, w, image, room, out);
}

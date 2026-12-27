// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

#include "rt_internal.h"
#include "host_types.inc"

struct LaunchRecord {
  uint32_t launches;
  uint32_t tpr;
  uint32_t r_spec;
  uint32_t entries;
  uint32_t threads;
  uint32_t factor_bytes;
  uint32_t smem_bytes;
};

static_assert(sizeof(SpkGdpDecodeArgs) == 128, "SpkGdpDecodeArgs layout");

static SpkRt runtime;
static uint32_t calls;
static LaunchRecord recorded;
static bool weaken;

template <uint32_t TPR, uint32_t R>
static SpkStatus launch_step(SpkRt* rt, const GdpStepP& p, uint32_t entries, uint32_t threads) {
  if (rt != &runtime) return SPK_E_INVALID;
  ++recorded.launches;
  recorded.tpr = TPR;
  recorded.r_spec = R;
  recorded.entries = entries;
  recorded.threads = threads;
  recorded.factor_bytes = p.factor_bytes;
  recorded.smem_bytes = p.at.bytes;
  return SPK_OK;
}

#include "guards.inc"

extern "C" SpkRt* reset_guard(bool mutant) {
  calls = 0;
  recorded = {};
  weaken = mutant;
  runtime.err[0] = '\0';
  return &runtime;
}

extern "C" uint32_t guard_calls() { return calls; }
extern "C" void guard_record(LaunchRecord* out) { *out = recorded; }
extern "C" const char* spk_rt_last_error(SpkRt* rt) { return rt ? rt->err : ""; }

extern "C" SpkStatus spk_k_gdp_decode(SpkRt* rt, const SpkGdpDecodeArgs* a) {
  ++calls;
  return (weaken ? weak_guard : normal_guard)(rt, a);
}

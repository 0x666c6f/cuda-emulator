// SPDX-License-Identifier: Apache-2.0
#ifndef __CUDACC__
#define CUDA_EMU_MAKE_FLOAT4
#endif
#include "setup.h"
#ifndef __CUDACC__
#include "integer.h"
#include "fsub_rn.h"
#endif
#include "k09_gdp.cuh"
#include "gdp.inc"

#ifndef __CUDACC__
namespace {
alignas(128) thread_local float sm[32768];
}
#endif

// Start at a post-gates record. Choose a first partial chunk, two more
// full chunks, and an end fragment. Row 12 writes a 64-token checkpoint.
constexpr U rows = 49, dk = 128, dv = 64, heads = 1, nh = 3;
constexpr U ch = dk * (nh + 1) + nh * dv, width = ch + dv;
constexpr U state = heads * dk * dv, entry = state + heads * ch * 3 / 2;
constexpr U voff = 4 + nh * dk, rech = voff + nh * dv + dk, records = heads * rows * rech;
constexpr U conv = ch * 2, inputs = rows * width / 2, slots = 3 * entry;
constexpr U extra = 32;
int main() {
  Words in(conv + inputs + 4 + slots + records + extra, guard);
  U seed = 0x2879861au;
  for (U j = 0; j < conv + inputs; ++j) in[j] = 0x3c003c00u | (step(seed) & 0x83ff83ffu);
  const U pos = conv + inputs;
  in[pos] = 1u;
  in[pos + 1] = in[pos + 2] = in[pos + 3] = 0u;
  U* src = in.data() + pos + 4;
  for (U j = 0; j < state; ++j) src[j] = 0x3c000000 | (step(seed) & 0x80ffffff);
  for (U j = state; j < entry; ++j) src[j] = 0x3c003c00u | (step(seed) & 0x83ff83ffu);
  for (U j = 0; j < rows; ++j) {
    U* tok = src + slots + j * rech;
    tok[0] = 0x3f600000 | (step(seed) & 0x001fffff);
    for (U k = 1; k <= nh; ++k) tok[k] = 0x3e000000 | (step(seed) & 0x00ffffff);
  }
  save("gdp.in", in);
  const size_t size = slots + records + extra;
  Buffers mem(in, size, conv);
  SpkSlotView view{};
  view.ring = mem.y;
  view.recurrent_bytes = entry * 4;
  view.ring_entries = 2;
  GdpP p{};
  p.u = reinterpret_cast<const BF*>(mem.x + conv);
  p.conv = reinterpret_cast<const BF*>(mem.x);
  p.rec = reinterpret_cast<float*>(mem.y + slots);
  p.bitmap = reinterpret_cast<const uint64_t*>(mem.x + pos);
  p.ckpt = reinterpret_cast<uint8_t*>(mem.y + 2 * entry);
  p.start_position = 51;
  p.s_bytes = state * 4;
  p.qscale = 0x1.6a09e6p-4f;
  p.ring_in = 0; p.ring_out = 1;
  p.rows = rows; p.heads = heads; p.dk = dk; p.dv = dv; p.nh = nh;
  p.width = width; p.ch = ch; p.qd = dk; p.kd = nh * dk; p.od = dv;
  p.koff = 4; p.voff = voff; p.qoff = voff + nh * dv; p.rech = rech;
  p.gated = 1;
  dim3 grid(heads, dv / kRunRows);
#ifdef __CUDACC__
  SpkSlotView* raw;
  check(cudaMalloc(&raw, sizeof(view)));
  check(cudaMemcpy(raw, &view, sizeof(view), cudaMemcpyHostToDevice));
  p.slot = raw;
  check(cudaMemcpy(mem.y, src, 4 * size, cudaMemcpyHostToDevice));
  check(cudaFuncSetAttribute(k_gdp_prep_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kRunSmem));
  k_gdp_prep_scan<<<grid, 256, kRunSmem>>>(p);
  check(cudaGetLastError());
  check(cudaFree(raw));
#else
  p.slot = &view;
  memcpy(mem.y, src, 4 * size);
  emu::shared_region(sm, sizeof(sm));
  emu::one_block_barrier(true);
  emu::run_grid(grid, 256, kRunSmem, [&] { k_gdp_prep_scan(p); });
  emu::one_block_barrier(false);
#endif
  Words out = mem.result();
  save("gdp.out", out);
  finite_output(out, entry, state);
  finite_output(out, 2 * entry, state);
  Words active;
  for (U j = 0; j < size; ++j) {
    bool output = j >= slots && j < slots + records && ((j - slots) % rech >= voff) &&
                  ((j - slots) % rech < voff + dv);
    if (output) active.push_back(out[j]);
    else if (!(j >= entry && j < slots && j % entry < state) && out[j] != src[j]) return 9;
  }
  if (active.size() != rows * dv) return 10;
  finite_output(active, 0, rows * dv);
  if (!memcmp(out.data() + entry, out.data() + 2 * entry, 4 * state)) return 11;
}

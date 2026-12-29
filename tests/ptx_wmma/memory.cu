// SPDX-License-Identifier: Apache-2.0
// Small instructions of memory: st.bulk, applypriority, discard, and the allocation class of a tensor map. The same source runs on a GB10 with nvcc and through tools/inline_ptx.py. memory OUT
#include "../ptx_bulk/common.h"

__global__ void zeros(Byte* out, Byte* lines) {
  SHARED
  const U step = blockIdx.x, at_ = 8 * (step * 5 % 29), bytes = 8 * (step * 7 % 61);
  if (threadIdx.x) return;
  for (U i = 0; i < 1024; ++i) smem[i] = Byte(i * 11 + step) | 1;
  if (step % 4 == 0) asm volatile("st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(smem) + at_), "l"(L(bytes)) : "memory");
  if (step % 4 == 1) asm volatile("st.bulk.weak.shared::cta [%0+16], %1, 0;" : : "r"(at(smem) + at_), "r"(bytes) : "memory");
  if (step % 4 == 2) asm volatile("st.bulk [%0], %1, 0;" : : "l"(smem + at_), "r"(bytes) : "memory");
  if (step % 4 == 3) asm volatile("st.bulk.weak [%0], 256, 0;" : : "l"(smem + at_) : "memory");
  for (U i = 0; i < 1024; ++i) out[step * 1024 + i] = smem[i];
  // A line that is discarded has a value again when all of it is written. The other one keeps its own.
  Byte* const mine = lines + step * 256;
  asm volatile("applypriority.global.L2::evict_normal [%0], 128;" : : "l"(mine) : "memory");
  asm volatile("applypriority.L2::evict_normal [%0+128], 128;" : : "l"(mine) : "memory");
  if (step & 1) asm volatile("discard.global.L2 [%0], 128;" : : "l"(mine) : "memory");
  else asm volatile("discard.L2 [%0], 128;" : : "l"(mine) : "memory");
  for (U i = 0; i < 128; i += 8) *(volatile L*)(mine + i) = step * 0x0101010101010101u + i;
}

struct alignas(128) Map { L w[16]; };
#define LARGE(SPACE, KIND, WHERE) asm volatile("{ .reg .pred p; tensormap.query.alloc_class_large" SPACE ".b1024 p, [%1]; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : KIND(WHERE) : "memory"); answers = answers * 2 + yes;
#define CHANGE(FIELDS, ...) asm volatile("tensormap.replace.tile." FIELDS " [%0]" __VA_ARGS__ : "memory");
// Changes of the class and of the address, the answers, and a tile through the map in the end.
__global__ void classes(const Map* from, Map* changed, L other, U* out) {
  SHARED
  const U step = blockIdx.x;
  Map* const m = (Map*)(smem + 1024);
  const U map = at(m), word = at(smem), tile = at(smem + 128);
  if (!threadIdx.x) {
    U yes, answers = 1;
    *m = *from;
    LARGE(".shared::cta", "l", (L)map) LARGE("", "l", m) LARGE(".global", "l", from)
    Random r{step};
    for (U k = 0; k < 9; ++k) {
      switch (r.below(8)) {
        case 0: CHANGE("alloc_large.shared::cta.b1024", ";" : : "r"(map)) break;
        case 1: CHANGE("alloc_small.shared::cta.b1024", ";" : : "r"(map)) break;
        case 2: CHANGE("alloc_large.b1024", ";" : : "l"(m)) break;
        case 3: CHANGE("global_address.alloc_large.shared::cta.b1024.b64", ", %1;" : : "r"(map), "l"(other + 256 * k)) break;
        case 4: CHANGE("global_address.alloc_small.b1024.b64", ", %1;" : : "l"(m), "l"(other + 256 * k)) break;
        case 5: CHANGE("global_address.alloc_same.shared::cta.b1024.b64", ", %1;" : : "r"(map), "l"(other + 256 * k)) break;
        case 6: CHANGE("alloc_large.global_address.shared::cta.b1024.b64", ", %1;" : : "r"(map), "l"(other + 256 * k)) break;
        default: CHANGE("global_address.shared::cta.b1024.b64", ", %1;" : : "r"(map), "l"(other + 256 * k)) break;
      }
      LARGE(".shared::cta", "l", (L)map) LARGE("", "l", m)
    }
    out[step * 128] = answers;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(word) : "memory");
  }
  asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cta.sync.aligned [%0], [%1], 128;" : : "l"(changed + step), "r"(map) : "memory");
  if (!threadIdx.x) {
    asm volatile("fence.proxy.tensormap::generic.acquire.cta [%0], 128;" : : "l"(changed + step) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 256;" : : "r"(word) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" : : "r"(tile), "l"(changed + step), "r"(step % 7 * 4), "r"(step % 5), "r"(word) : "memory");
    U done;
    do asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(word) : "memory");
    while (!done);
    U yes, answers = 0;
    LARGE(".global", "l", changed + step)
    out[step * 128 + 1] = answers;
    for (U i = 0; i < 64; ++i) out[step * 128 + 2 + i] = ((U*)(smem + 128))[i];
  }
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f || cuInit(0)) return 2;
  Gpu<Byte> out(128 * 1024), lines(128 * 256 + 128);
  Byte* const first = (Byte*)(((L)lines.p + 127) & ~L(127));
  launch(128, 32, 1, 1024, zeros, out.p, first);
  save(f, out.back());
  std::vector<Byte> all = lines.back();
  save(f, std::vector<Byte>(all.begin() + (first - lines.p), all.begin() + (first - lines.p) + 128 * 256));
  std::vector<U> tensor(16384);
  for (U i = 0; i < tensor.size(); ++i) tensor[i] = i * 0x9E3779B9u;
  Gpu<U> data(tensor);
  Map map;
  const cuuint64_t dims[2] = {32, 32}, stride[1] = {128};
  const cuuint32_t box[2] = {8, 8}, steps[2] = {1, 1};
  if (cuTensorMapEncodeTiled((CUtensorMap*)&map, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, data.p, dims, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return 3;
  Gpu<Map> maps(std::vector<Map>(1, map)), changed(256);
  Gpu<U> seen(256 * 128);
  launch(256, 32, 1, 2048, classes, maps.p, changed.p, (L)data.p + 1024, seen.p);
  save(f, seen.back());
  return fclose(f) ? 5 : 0;
}

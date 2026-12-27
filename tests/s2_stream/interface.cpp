// SPDX-License-Identifier: Apache-2.0
// A synthetic launcher over the adapter's opt-in stream. Built once more without the opt-in for the default mode.
#ifndef DEFAULT_ADAPTER
#define SPARKPLUG_EMU_SYNC_STREAM
#endif
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <cuda_emu.h>

namespace {
constexpr unsigned kBlocks = 7;
alignas(128) thread_local uint8_t shared[4096];
uint32_t order[kBlocks];

#ifdef DEFAULT_ADAPTER
SpkStatus dropped(SpkRt* rt, int* calls) {
  SPK_CUDA(rt, ++*calls);
  return SPK_OK;
}
}  // namespace

int main() {
  SpkRt* rt = emu::runtime(1);
  int calls = 0;
  const bool same = dropped(rt, &calls) == SPK_OK && !calls && !rt->probe_out && !rt->stream;
  puts(same ? "default: calls dropped, no probe, no stream" : "default changed");
  return !same;
}
#else
struct P {
  uint32_t* count;
  uint32_t at;
};
__global__ void k_order(P p) {
  if (threadIdx.x) return;
  const uint32_t turn = atomicAdd(&p.count[p.at], 1u);
  if (turn < kBlocks) order[turn] = blockIdx.x;
}

const char* mode;
bool is(const char* name) { return !strcmp(mode, name); }
void require(bool ok, const char* what) {
  if (!ok) {
    fprintf(stderr, "FAIL %s\n", what);
    exit(1);
  }
}

cudaError_t failing() { return 801; }
SpkStatus error(SpkRt* rt) {
  SPK_CUDA(rt, failing());
  return SPK_OK;
}

SpkStatus launcher(SpkRt* rt, uint32_t got[4], uint8_t* to, uint8_t* from) {
  CUstream_st other{};
  P p{(uint32_t*)rt->probe_out, is("kernel_past_probe") ? 4u : 3u};
  SPK_CUDA(rt, cudaMemsetAsync(p.count, 0, is("fill_past_probe") ? 17 : 16, is("fill_null_stream") ? nullptr : rt->stream));
  if (is("side_lane")) rt->lane = 1;
  if (is("attribute")) rt->pdl = 1;
  if (is("launch_other_stream")) rt->stream = &other;
  if (is("attribute")) spk_launch(rt, k_order, kBlocks, 32, 0, p);
  else spk_launch_alone(rt, k_order, kBlocks, 32, 0, p);
  SPK_TRY(spk_launched(rt, "order"));
  if (!is("early_read")) SPK_CUDA(rt, cudaStreamSynchronize(is("sync_other_stream") ? &other : rt->stream));
  SPK_CUDA(rt, cudaMemcpy(got, is("read_past_probe") ? p.count + 1 : p.count, 16, is("read_kind") ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost));
  SPK_CUDA(rt, cudaMemcpy2DAsync(is("copy_overlap") ? from + 1 : to, is("copy_shape") ? 2 : 8, from, 4, 3, 2,
                                 is("copy_kind") ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, is("copy_other_stream") ? &other : rt->stream));
  require(rt->stream->busy, "a copy leaves the stream busy");
  SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));
  return SPK_OK;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  mode = argv[1];
  emu::shared_region(shared, sizeof shared);
  if (is("no_runtime")) cudaStreamSynchronize(nullptr);
  SpkRt* rt = emu::sync_runtime(1);
  if (is("second_runtime")) emu::sync_runtime(1);
  if (is("inside_kernel")) emu::run_grid(1, 32, 0, [&] { cudaStreamSynchronize(rt->stream); });
  if (is("error")) {
    require(error(rt) == SPK_E_CUDA && !strcmp(rt->err, "failing(): CUDA error"), "error status and text");
    puts("SPK_E_CUDA failing(): CUDA error");
    return 0;
  }
  uint32_t got[4] = {9, 9, 9, 9};
  uint8_t from[8] = {1, 2, 3, 4, 5, 6, 7, 8}, to[16];
  memset(to, 0xEE, sizeof to);
  require(launcher(rt, got, to, from) == SPK_OK, "launcher status");
  if (!is("values")) return 3;  // a refusal that did not stop
  const uint8_t want[16] = {1, 2, 3, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 5, 6, 7, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE};
  require(!got[0] && !got[1] && !got[2] && got[3] == kBlocks, "probe");
  require(!memcmp(to, want, sizeof want), "pitched copy");
  require(!rt->stream->busy, "the last fence");
  for (uint32_t block : order) printf("%u ", block);
  puts("");
}
#endif

// SPDX-License-Identifier: Apache-2.0
// Checked launches in a program that also has unchecked ones, from plain.cpp.
#define SPARKPLUG_EMU_SYNC_STREAM
#include <cuda_emu.h>

int plain_launch(const cudaLaunchConfig_t* config, void (*kernel)());

static unsigned calls;
static void k_tick() { ++calls; }

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const auto is = [&](const char* name) { return !strcmp(argv[1], name); };
  alignas(128) static thread_local uint8_t shared[4096];
  emu::shared_region(shared, sizeof shared);
  SpkRt* rt = emu::sync_runtime(1);
  CUstream_st* const own = rt->stream;
  CUstream_st other{};
  for (cudaStream_t stream : {cudaStream_t(nullptr), &other, own}) {
    const cudaLaunchConfig_t config = {1, 32, 0, stream, nullptr, 0};
    plain_launch(&config, k_tick);
  }
  if (calls != 96 || own->busy || other.busy) return 3;  // a plain launch was checked

  if (is("side_lane")) rt->lane = 1;
  if (is("launch_other_stream")) rt->stream = &other;
  spk_launch_alone(rt, k_tick, 1, 32, 0);
  if (is("early_read")) {
    uint32_t got[4];
    cudaMemcpy(got, rt->probe_out, sizeof got, cudaMemcpyDeviceToHost);
  }
  printf("calls %u busy %d\n", calls, own->busy);
}

// In the emulator of main: g++ -DCUDA_EMU_ENABLE_VECTORS -include cuda_builtins.h
#include "kernel.cu"

#include "records.h"

alignas(128) thread_local int shared[1024];

int main() {
  alignas(256) static unsigned char in[16 * kThreads], out[16 * kThreads];
  emu::shared_region(shared, sizeof shared);
  bool ok = head();
  uint32_t number = 0;
#define RUN(T, n, bytes)                                                                                                                         \
  inputs(in, n, bytes);                                                                                                                          \
  memset(out, 0xEE, sizeof out);                                                                                                                 \
  emu::weights(in, size_t(n) * bytes * kThreads); /* exactly the array */                                                                        \
  emu::run_grid(kBlocks, kBlock, 0, [&] { load_##T(reinterpret_cast<const types::T##_t*>(in), reinterpret_cast<types::T##_t*>(out)); });          \
  ok = ok && record(#T, number++, sizeof(types::T##_t), out);
  TYPES(RUN)
  return ok && end() ? 0 : 1;
}

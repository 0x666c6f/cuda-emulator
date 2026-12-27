/* Opt-in CPU check from the emulator root, with cuda=$SPARKPLUG/crates/sparkplug-cuda:
   g++ -std=c++17 -O2 -Wno-attributes -fno-extern-tls-init -ffp-contract=off \
     -Iadapters/sparkplug -Iemu -Iemu/include -I"$cuda/kernels" -I"$cuda/shim" -I"$cuda/include" \
     tests/adapter_expert_next.cpp adapters/sparkplug/runtime.cpp -Wl,--wrap=calloc -o "$out" && "$out"
*/
#include <cuda_emu.h>

extern "C" SpkRt* emu_runtime(int);
extern "C" void* __real_calloc(size_t, size_t);

// Measure the actual request before reading any bytes. Allocator padding is not part of the buffer.
static void* allocation;
static size_t bytes;
extern "C" void* __wrap_calloc(size_t count, size_t size) {
  allocation = __real_calloc(count, size);
  bytes = count * size;
  return allocation;
}

static bool check(const char* name, SpkRt* (*create)(int)) {
  constexpr size_t queues = 4u * SPK_EXPERT_NEXT_BYTES;
  constexpr size_t total = queues + SPK_EXPERT_RING_BYTES;
  allocation = nullptr;
  SpkRt* rt = create(3);
  if (!rt || !allocation || rt->expert_next != allocation || bytes != total) {
    fprintf(stderr, "%s: expected expert_next calloc of %zu bytes, observed %zu\n", name, total, bytes);
    return false;
  }
  auto* p = static_cast<unsigned char*>(rt->expert_next);
  for (size_t i = 0; i < total; ++i) {
    if (p[i]) {
      fprintf(stderr, "%s: expert_next byte %zu is not zero\n", name, i);
      return false;
    }
  }
  printf("%s: %zu queue bytes and %zu ring bytes zero\n", name, queues, total - queues);
  free(rt->expert_next);
  delete rt;
  return true;
}

int main() {
  const bool cpp = check("emu::runtime", emu::runtime);
  const bool c = check("emu_runtime", emu_runtime);
  return cpp && c ? 0 : 1;
}

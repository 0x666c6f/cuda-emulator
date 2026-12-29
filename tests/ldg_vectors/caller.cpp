// __ldg itself, where it must refuse: it asks before it reads. Every address here is one of a live object of the type, so a
// load that is not refused reads that. The race check is linked for one thing: it counts the reads of a registered buffer.
#include <signal.h>

#include "api.h"
#include "cuda_builtins.h"
#include "shared_races.h"

namespace {
alignas(128) unsigned char shared[4096];

unsigned long long reads() { return emu::global_accesses_checked(); }
void at_abort(int) { fprintf(stderr, "%llu reads\n", reads()); }

// Two callers that are wrong, to show that the count tells them.
template <class V>
V reads_first(const V* p) {
  V value;
  memcpy(&value, p, sizeof value);
  emu::check_load<V>(p);
  return value;
}
template <class V>
V never_asks(const V* p) {
  V value;
  memcpy(&value, p, sizeof value);
  return value;
}

template <class V>
int call(const char* mode) {
  struct alignas(16) Storage { uint32_t pad; V member; alignas(16) V tail; };
  static Storage data{};
  static V elsewhere{};
  const auto is = [mode](const char* name) { return !strcmp(mode, name); };
  const bool accepted = is("accepted") || is("accepted-const"), constant = is("accepted-const") || is("outside-const") || is("const4");
  uint32_t words[sizeof(V) / 4];
  for (uint32_t i = 0; i < sizeof(V) / 4; ++i) words[i] = 0x2000005a | i << 8;
  memcpy(&data.member, words, sizeof words);
  memcpy(&data.tail, words, sizeof words);
  const V* address = &data.tail;
  if (is("host4") || is("const4")) {
    if (sizeof(V) != 8) return 2;  // four components have no object at such an address
    address = &data.member;
    if (reinterpret_cast<uintptr_t>(address) % 8 != 4) return 2;
    emu::weights(&data, sizeof data);
  } else if (accepted) {
    emu::weights(&data, sizeof data);
  } else if (is("short")) {
    emu::weights(&data, offsetof(Storage, tail) + sizeof(V) - 1);
  } else if (is("outside") || is("outside-const") || is("reads-first") || is("never-asks")) {
    emu::weights(&elsewhere, sizeof elsewhere);
  } else {
    return 2;
  }
  emu::register_global_memory(&data, sizeof data);
  signal(SIGABRT, at_abort);
  V result{};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (is("reads-first")) result = reads_first(address);
    else if (is("never-asks")) result = never_asks(address);
    else if (constant) result = __ldg<const V>(address);
    else result = __ldg(address);
  });
  fwrite(&result, sizeof result, 1, stdout);
  fprintf(stderr, "returned, %llu reads\n", reads());
  return accepted ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 3) return 2;
  if (!strcmp(argv[1], "uint2")) return call<uint2>(argv[2]);
  if (!strcmp(argv[1], "float2")) return call<float2>(argv[2]);
  if (!strcmp(argv[1], "uint4")) return call<uint4>(argv[2]);
  if (!strcmp(argv[1], "float4")) return call<float4>(argv[2]);
  return 2;
}

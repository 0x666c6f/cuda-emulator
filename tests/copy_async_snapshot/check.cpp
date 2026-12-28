// Regression checks for emu::copy_async issue-time snapshotting and argument guards.
#include "api.h"
#include "cuda_builtins.h"

#include <cstdio>
#include <cstring>
#include <string>

alignas(128) thread_local uint8_t shared[4096 + 64];

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string mode = argc > 1 ? argv[1] : "snapshot";
  if (mode == "copy_async_size") {
    alignas(16) uint32_t src[4] = {};
    emu::run_grid(1, 32, 64, [&] {
      if (threadIdx.x == 0) emu::copy_async(shared, src, 12u);
    });
    return 2;
  }
  if (mode == "copy_async_host") {
    alignas(16) uint32_t src[4] = {};
    emu::copy_async(shared, src, 16u);
    return 2;
  }
  if (mode != "snapshot") return 2;

  alignas(16) uint32_t src[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  uint32_t seen[4] = {};
  emu::run_grid(1, 32, 64, [&] {
    if (threadIdx.x == 0) {
      emu::copy_async(shared, src, 16u);
      emu::copies_commit();
      src[0] = 0xDEADBEEFu;
      src[1] = 0xCAFEBABEu;
      src[2] = 0x01020304u;
      src[3] = 0x05060708u;
      emu::copies_wait<0>();
      memcpy(seen, shared, 16u);
    }
  });
  if (seen[0] != 0x11111111u || seen[1] != 0x22222222u || seen[2] != 0x33333333u || seen[3] != 0x44444444u) {
    fprintf(stderr, "copy_async read mutated src at wait time: %08x %08x %08x %08x\n", seen[0], seen[1], seen[2], seen[3]);
    return 1;
  }
  return 0;
}

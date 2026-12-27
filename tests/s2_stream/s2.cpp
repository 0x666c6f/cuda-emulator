// SPDX-License-Identifier: Apache-2.0 AND MIT
// MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
// Sparkplug's own spk_rt_s2_pack, from its first fill to the installed planes.
#define SPARKPLUG_EMU_SYNC_STREAM
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ATOMIC_MAX_U32
#include <cuda_emu.h>

#include "k08_s2.cuh"
#include "s2_shared.h"
#include "sparkplug_s2.h"

#include "pack.inc"

namespace {
constexpr size_t kGuardBytes = 128;
struct Buffer {
  std::vector<uint8_t> all;
  uint8_t* data;
  size_t size;
  explicit Buffer(size_t n) : all(n + 3 * kGuardBytes, 0xA5), size(n) {
    data = (uint8_t*)(((uintptr_t)all.data() + 2 * kGuardBytes - 1) & ~(uintptr_t)(kGuardBytes - 1));
  }
  void guards() const {
    for (const uint8_t* p = all.data(); p != all.data() + all.size(); p++)
      if ((p < data || p >= data + size) && *p != 0xA5) emu::stop("buffer guard");
  }
};
}  // namespace

/* Reads the records from stdin. Writes the status, the statistics, the image and the records. */
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  const auto is = [&](const char* name) { return !strcmp(mode, name); };
  constexpr unsigned n = 3;
  Buffer records(n * kRecord), image(n * kPlane);
  if (fread(records.data, 1, records.size, stdin) != records.size || fgetc(stdin) != EOF) return 2;

  bind_s2_shared();
  require_s2_shared();
  SpkRt* rt = emu::sync_runtime(1);
  SpkWeight w{};
  w.dev = records.data;
  w.bytes = records.size;
  w.format = SPK_FMT_MXFP4;
  w.n = kMid;
  w.k = kLat;
  w.stride_bytes = kRecord;
  void* to = image.data;
  if (is("side")) rt->lane = 1;
  if (is("null_stream")) rt->stream = nullptr;
  if (is("capture")) rt->capturing = 1;
  if (is("offset")) to = image.data + 1;
  SpkS2Stats stats;
  memset(&stats, 0xA9, sizeof stats);
  emu::B.rng = 133;
  const int32_t status = spk_rt_s2_pack(rt, &w, to, !is("keep"), &stats);
  require_s2_shared();
  records.guards();
  image.guards();
  if (emu::sync_stream->busy) emu::stop("a return before the last fence");
  if (rt->err[0]) fprintf(stderr, "%s\n", rt->err);
  fwrite(&status, 4, 1, stdout);
  fwrite(&stats, sizeof stats, 1, stdout);
  fwrite(image.data, 1, image.size, stdout);
  fwrite(records.data, 1, records.size, stdout);
  return fflush(stdout) || ferror(stdout) ? 2 : 0;
}

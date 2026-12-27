// SPDX-License-Identifier: Apache-2.0
#include "reference.h"
#include "ptx_traps.h"
#include "common.cuh"
#include "sparkplug_columns.h"
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#define cudaLaunchKernelEx run_checked_grid
#include "launch_ex.h"
#undef cudaLaunchKernelEx

// Keep common.cuh's spk_launch_alone, SPK_CUDA and the original launcher.
// The only supported runtime calls are the synchronous effects of this exact stream trace.
namespace {
void require(bool ok, const char* reason) {
  if (!ok) {
    fprintf(stderr, "REFUSED: %s\n", reason);
    exit(2);
  }
}

enum Step { Start, Count, Fence, Read, Codes, Scales, Copy, Finish, Done };
struct Trace {
  Step step;
  uint8_t *records, *image;
  uint32_t* count;
  unsigned room, first = 0, batches = 0, launches = 0;
  unsigned batch() const { return std::min(room, ref::experts - first); }
  uint8_t* w2() const { return records + first * ref::stride + ref::matrix; }
} trace;

using cudaError_t = int;
enum { cudaSuccess = 0, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
const char* cudaGetErrorString(int) { return "unexpected runtime error"; }

int cudaMemsetAsync(void* dst, int v, size_t bytes, cudaStream_t stream) {
  require(trace.step == Start && !stream && dst == trace.count && !v && bytes == 12, "counter clear");
  memset(dst, 0, bytes);
  trace.step = Count;
  return 0;
}
int cudaStreamSynchronize(cudaStream_t stream) {
  require(!stream && (trace.step == Fence || trace.step == Finish), "stream fence");
  trace.step = trace.step == Fence ? Read : Done;
  return 0;
}
int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
  require(trace.step == Read && src == trace.count && bytes == 12 && kind == cudaMemcpyDeviceToHost, "counter read");
  memcpy(dst, src, bytes);
  trace.step = trace.count[2] ? Done : Codes;
  return 0;
}
int cudaMemcpy2DAsync(void* dst, size_t pitch, const void* src, size_t source_pitch, size_t width,
                      size_t height, int kind, cudaStream_t stream) {
  require(trace.step == Copy && dst == trace.w2() && src == trace.image && pitch == ref::stride &&
          source_pitch == ref::matrix && width == ref::matrix && height == trace.batch() &&
          kind == cudaMemcpyDeviceToDevice && !stream, "pitched copy");
  for (size_t r = 0; r < height; ++r)
    memcpy(static_cast<uint8_t*>(dst) + r * pitch, static_cast<const uint8_t*>(src) + r * source_pitch, width);
  trace.first += height;
  ++trace.batches;
  trace.step = trace.first == ref::experts ? Finish : Codes;
  return 0;
}
}  // namespace

// Byte slices of k08_columns.cu generated from the pinned file in a temporary directory.
#include "storage.inc"

template <class K>
int cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kernel)(K), K& p) {
  const auto& [grid, block, smem, stream, attrs, count] = *cfg;
  require(grid.y == 1 && grid.z == 1 && block.x == 256 && block.y == 1 && block.z == 1 &&
          !smem && !stream && !count, "launch config");
  require(p.w2 == trace.w2() && p.image == trace.image && p.stride == ref::stride && p.count == trace.count,
          "kernel arguments");
  if (trace.step == Count) {
    require(kernel == k_columns_scales<false> && grid.x == 36, "count launch");
    trace.step = Fence;
  } else if (trace.step == Codes) {
    require(kernel == k_columns_codes && grid.x == 48 * trace.batch(), "code launch");
    trace.step = Scales;
  } else {
    require(trace.step == Scales && kernel == k_columns_scales<true> && grid.x == 3 * trace.batch(), "scale launch");
    trace.step = Copy;
  }
  ++trace.launches;
  return run_checked_grid(cfg, kernel, p);
}

namespace {
struct Buffer {
  size_t size;
  uint8_t* data;
  explicit Buffer(size_t n) : size(n) {
    void* ptr = nullptr;
    require(posix_memalign(&ptr, 128, n + 256) == 0, "allocation");
    memset(ptr, 0xd3, n + 256);
    data = static_cast<uint8_t*>(ptr) + 128;
  }
  Buffer(const Buffer&) = delete;
  ~Buffer() { free(data - 128); }
  void guards() const {
    for (size_t i = 0; i < 128; ++i)
      require((data - 128)[i] == 0xd3 && data[size + i] == 0xd3, "buffer guard");
  }
};

void compare(const char* label, const uint8_t* want, const uint8_t* got, size_t n) {
  if (!memcmp(want, got, n)) return;
  size_t at = 0;
  while (at < n && want[at] == got[at]) ++at;
  fprintf(stderr, "%s byte=%zu want=%02x got=%02x\n", label, at, want[at], got[at]);
  exit(1);
}

constexpr unsigned seed = 133;  // warp schedule and fault row within the first tile
enum Mode { Valid, Short, Capture, Offset, Converted, Partial, InvalidExponent, FlipCode, FlipScale };
void check(const char* population, const ref::Bytes& input, const ref::Expected& want, unsigned room, Mode mode) {
  Buffer records(input.size()), image(room * ref::matrix), probe(12);
  memcpy(records.data, input.data(), input.size());
  memset(image.data, 0x5a, image.size);
  SpkRt rt{};
  rt.probe_out = reinterpret_cast<unsigned long long*>(probe.data);
  SpkWeight w{};
  w.dev = records.data;
  w.bytes = records.size;
  w.format = 19;
  w.n = ref::cols;
  w.k = ref::rows;
  w.stride_bytes = ref::stride;
  w.sub_offsets[1] = ref::codes;
  w.sub_offsets[2] = ref::matrix;
  w.sub_offsets[3] = ref::matrix + ref::codes;
  size_t bytes = image.size;
  const char* error = nullptr;
  switch (mode) {
    case Short: bytes = ref::matrix - 1; error = "spk_rt_w2_columns: the image has room for no expert"; break;
    case Capture: rt.capturing = 1; error = "reordering experts during a graph capture"; break;
    case Offset: w.dev = records.data + 1; error = "spk_rt_w2_columns: experts and image must be line-aligned"; break;
    case Converted: w.aux = 1; [[fallthrough]];
    case Partial:
      if (mode == Partial) --w.bytes;
      error = "spk_rt_w2_columns: not MXFP4 experts [4096, 768] by row";
      break;
    default: break;
  }
  // Flip a bit in the last expert of the two-expert tail, after freezing the reference.
  auto last = records.data + records.size - ref::matrix;
  if (mode == FlipCode) last[seed * 2048 + 17] ^= 1;
  if (mode == FlipScale) last[ref::codes + seed * 128 + 17] ^= 1;
  auto counters = reinterpret_cast<uint32_t*>(probe.data);
  trace = {Start, records.data, image.data, counters, room};
  emu::B.rng = seed;
  SpkColumnsStats stats{};
  memset(&stats, 0xa9, sizeof stats);
  auto status = spk_rt_w2_columns(&rt, &w, image.data, bytes, &stats);
  records.guards();
  image.guards();
  probe.guards();
  if (error) {
    require(status == (mode == Capture ? SPK_E_CAPTURE : SPK_E_INVALID) && !strcmp(rt.err, error) &&
            trace.step == Start && !trace.launches, "rejection path");
    compare("stats", ref::Bytes(sizeof stats, 0xa9).data(), reinterpret_cast<uint8_t*>(&stats), sizeof stats);
    compare("probe", ref::Bytes(12, 0xd3).data(), probe.data, 12);
  } else {
    unsigned batches = want.invalid ? 0 : (ref::experts + room - 1) / room;
    require(status == SPK_OK && trace.step == Done && trace.batches == batches &&
            trace.launches == 1 + 2 * batches, "incomplete trace");
    require(stats.experts == 12 && stats.far_rows == want.far && stats.crowded == want.crowded &&
            stats.aux == (want.invalid ? 0u : want.crowded ? 2u : 1u), "stats");
    require(counters[0] == want.far && counters[1] == want.crowded && counters[2] == want.invalid, "counts");
  }
  // Last writer of each scratch slot, including unused capacity and the short final batch.
  ref::Bytes scratch(image.size, 0x5a);
  if (!error && !want.invalid)
    for (unsigned e = 0; e < ref::experts; ++e)
      memcpy(scratch.data() + e % room * ref::matrix, want.data.data() + e * ref::stride + ref::matrix, ref::matrix);
  compare("records", error ? input.data() : want.data.data(), records.data, records.size);
  compare("scratch", scratch.data(), image.data, image.size);
  memset(image.data, 0xa5, image.size);
  compare("after poison", error ? input.data() : want.data.data(), records.data, records.size);
  printf("%s room=%u mode=%d status=%d launches=%u batches=%u far=%u crowded=%u invalid=%u aux=%u\n",
         population, room, mode, status, trace.launches, trace.batches, error ? 0 : stats.far_rows, error ? 0 : stats.crowded, error ? 0 : counters[2],
         error ? 0 : stats.aux);
}
}  // namespace

int main(int argc, char** argv) {
  alignas(128) static thread_local uint8_t guard[4096];
  emu::shared_region(guard, sizeof guard);
  if (argc == 2) {
    require(!strcmp(argv[1], "code") || !strcmp(argv[1], "scale"), "unknown fault");
    auto input = ref::records(true);
    check("many", input, ref::Expected(input), 5, !strcmp(argv[1], "code") ? FlipCode : FlipScale);
    return 3;
  }
  require(argc == 1, "arguments");
  for (bool many : {false, true}) {
    auto input = ref::records(many);
    ref::Expected want(input);
    require(want.far == (many ? 3154u : 165u) && want.crowded == (many ? 18u : 0u) && !want.invalid, "population");
    for (unsigned room : {12, 5, 1, 15}) check(many ? "many" : "few", input, want, room, Valid);
    if (many) continue;
    for (Mode mode : {Short, Capture, Offset, Converted, Partial}) check("boundary", input, want, 1, mode);
    for (int exponent : {0, 255}) {
      input.back() = exponent;
      ref::Expected invalid(input);
      require(invalid.invalid == 1, "invalid row");
      check(exponent ? "exp255" : "exp0", input, invalid, 1, InvalidExponent);
    }
  }
}

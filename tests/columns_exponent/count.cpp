// CPU-only count fixture. The only kernel here classifies rows of the fixed test input.
#include <sys/mman.h>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr size_t kExperts = 12, kRows = 768, kGroups = 128, kTile = 256;
constexpr size_t kCodes = kRows * 4096 / 2, kMatrix = kCodes + kRows * kGroups;
constexpr size_t kStride = 2 * kMatrix, kGuard = 128;
alignas(128) thread_local uint8_t shared_guard[4096];

struct Protected {
  size_t size;
  uint8_t* base;
  uint8_t* data;

  explicit Protected(size_t bytes) : size(bytes + 2 * kGuard) {
    base = static_cast<uint8_t*>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) emu::stop("mmap");
    data = base + kGuard;
    if (uintptr_t(data) % 128) emu::stop("alignment");
    memset(base, 0xd3, kGuard);
    memset(data + bytes, 0xc7, kGuard);
  }
  Protected(const Protected&) = delete;
  Protected& operator=(const Protected&) = delete;
  ~Protected() { munmap(base, size); }
  void seal() const {
    if (mprotect(base, size, PROT_READ)) emu::stop("mprotect");
  }
};

struct Stats {
  uint32_t experts, far_rows, crowded, aux;
};
static_assert(sizeof(Stats) == 16);
struct Capture {
  uint32_t status;
  Stats stats;
  uint32_t probe[3];
  uint8_t rows[kExperts * kRows];
};
static_assert(sizeof(Capture) == 32 + kExperts * kRows);

// One lane per row. Only the emulator's serial fibers access the per-block totals.
void count_row(const uint8_t* matrix, size_t stride, uint32_t* probe, uint8_t* rows) {
  const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockDim.x != kTile || index >= kExperts * kRows || rows[index] != 0xee)
    emu::stop("row visit");
  const uint8_t* group = matrix + index / kRows * stride + kCodes + index % kRows * kGroups;
  uint8_t low = 255, high = 0;
  for (size_t g = 0; g < kGroups; ++g) {
    low = min(low, group[g]);
    high = max(high, group[g]);
  }
  const bool invalid = low == 0 || high == 255;
  rows[index] = (high - low > 3 ? 1 : 0) | (invalid ? 2 : 0);
  __syncthreads();
  if (threadIdx.x != 0) return;
  uint32_t far = 0;
  for (size_t i = index; i < index + kTile; ++i) {
    far += rows[i] & 1;
    probe[2] += rows[i] >> 1;
  }
  // A tile is crowded only when it has more than 24 far rows.
  probe[1] += far > 24;
  probe[0] += far;
}

void launch(dim3 grid, dim3 block, size_t shared, const uint8_t* records, const uint8_t* matrix,
            size_t stride, uint32_t* probe, uint8_t* rows) {
  fprintf(stderr, "count %u,%u,%u %u,%u,%u %zu %td %zu\n", grid.x, grid.y, grid.z, block.x,
          block.y, block.z, shared, matrix - records, stride);
  emu::run_grid(grid, block, shared, [=] { count_row(matrix, stride, probe, rows); });
}

enum class Fault { None, NoLaunch, NoReturn };

template <Fault fault>
uint32_t preflight(const Protected& records, const Protected& scratch, Capture& out) {
  if (records.size != kExperts * kStride + 2 * kGuard || scratch.size != 3 * kMatrix + 2 * kGuard)
    emu::stop("buffer size");
  uint32_t probe[3];
  memset(probe, 0, sizeof probe);
  fprintf(stderr, "zero %zu\n", sizeof probe);
  if constexpr (fault != Fault::NoLaunch) {
    launch(kExperts * kRows / kTile, kTile, 0, records.data, records.data + kMatrix, kStride,
           probe, out.rows);
  }
  memcpy(out.probe, probe, sizeof probe);
  fprintf(stderr, "read %zu\n", sizeof probe);
  out.stats = {kExperts, out.probe[0], out.probe[1], 0};
  if constexpr (fault == Fault::NoLaunch) return 0;  // A stub reporting success.
  if constexpr (fault != Fault::NoReturn) {
    if (out.probe[2] != 0) return 0;
  }
  // First operation past the return is forbidden. Do not implement a write path.
  fprintf(stderr, "forbidden write phase\n");
  return 2;
}

void emit(const void* bytes, size_t size) {
  if (fwrite(bytes, 1, size, stdout) != size) emu::stop("short capture");
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared_guard, sizeof shared_guard);
  Protected records(kExperts * kStride), scratch(3 * kMatrix);
  if (fread(records.data, 1, kExperts * kStride, stdin) != kExperts * kStride ||
      fgetc(stdin) != EOF || ferror(stdin)) return 3;
  memset(scratch.data, 0x5a, 3 * kMatrix);
  records.seal();
  scratch.seal();

  Capture out;
  memset(&out, 0xee, sizeof out);
  if (argc != 2) return 3;
  if (!strcmp(argv[1], "normal"))
    out.status = preflight<Fault::None>(records, scratch, out);
  else if (!strcmp(argv[1], "no-launch"))
    out.status = preflight<Fault::NoLaunch>(records, scratch, out);
  else if (!strcmp(argv[1], "no-return"))
    out.status = preflight<Fault::NoReturn>(records, scratch, out);
  else
    return 3;

  emit(&out, sizeof out);
  emit(records.base, records.size);
  emit(scratch.base, scratch.size);
  return fflush(stdout) == 0 ? 0 : 3;
}

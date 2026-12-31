// cudaLaunchKernelEx on the CPU: geometry, arguments, order, attributes and refusals. Built and driven by check.py.
#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"  // behind the builtins on purpose: gridDim and blockDim are macros by now

#include <string>

namespace {
constexpr size_t kGuard = 4096, kSmem = 4096;
alignas(128) uint8_t region[kSmem + kGuard];

// The fields by position, for the same reason.
cudaLaunchConfig_t config(dim3 grid, dim3 block, size_t smem = 0, cudaLaunchAttribute* attrs = nullptr, unsigned count = 0,
                          cudaStream_t stream = nullptr) {
  return {grid, block, smem, stream, attrs, count};
}

bool all = true;
void expect(const char* what, uint64_t seed, bool ok) {
  if (!ok) printf("seed %u: %s is wrong\n", unsigned(seed), what);
  all &= ok;
}

// ---- geometry: which thread wrote each word, and what it saw

struct Seen {
  uint32_t runs, thread, grid[3], block[3], at[3];
};
constexpr uint32_t kX = 3, kY = 2, kZ = 4, kThreads = 64;
Seen seen[kX * kY * kZ * kThreads + 1];

void k_geometry(Seen* out) {
  Seen& s = out[((blockIdx.z * kY + blockIdx.y) * kX + blockIdx.x) * kThreads + threadIdx.x];
  s = {s.runs + 1u, threadIdx.x, {gridDim.x, gridDim.y, gridDim.z}, {blockDim.x, blockDim.y, blockDim.z},
       {blockIdx.x, blockIdx.y, blockIdx.z}};
}

void geometry(uint64_t seed) {
  memset(seen, 0, sizeof seen);
  const cudaLaunchConfig_t c = config(dim3(kX, kY, kZ), kThreads);
  expect("the result", seed, cudaLaunchKernelEx(&c, k_geometry, seen) == 0);
  bool ok = seen[kX * kY * kZ * kThreads].runs == 0;
  for (uint32_t z = 0; z < kZ; z++)
    for (uint32_t y = 0; y < kY; y++)
      for (uint32_t x = 0; x < kX; x++)
        for (uint32_t t = 0; t < kThreads; t++) {
          const Seen want = {1, t, {kX, kY, kZ}, {kThreads, 1, 1}, {x, y, z}};
          ok &= memcmp(&seen[((z * kY + y) * kX + x) * kThreads + t], &want, sizeof want) == 0;
        }
  expect("the geometry", seed, ok);
}

// ---- shared memory: exactly the bytes asked for

void k_smem(uint8_t* out, uint32_t bytes) {
  for (uint32_t i = threadIdx.x; i < bytes; i += blockDim.x) region[i] = uint8_t(i * 7u + 3u);
  __syncthreads();
  if (threadIdx.x == 0) memcpy(out, region, bytes);
  if (threadIdx.x == 0) out[bytes] = emu::B.sm_size == bytes;
}

void shared(uint64_t seed) {
  static uint8_t out[kSmem + 1];
  for (uint32_t bytes : {0u, 16u, uint32_t(kSmem)}) {
    memset(out, 0, sizeof out);
    const cudaLaunchConfig_t c = config(1, 32, bytes);
    cudaLaunchKernelEx(&c, k_smem, out, bytes);
    bool ok = out[bytes] == 1;
    for (uint32_t i = 0; i < bytes; i++) ok &= out[i] == uint8_t(i * 7u + 3u);
    expect("the shared memory", seed, ok);
  }
}

// ---- arguments

int conversions = 0;
struct Counted {
  uint32_t v;
  operator uint64_t() const { return conversions++, 0x100000000ull + v; }
};
struct Params {
  uint32_t words[40];
  const uint32_t* from;
  uint32_t scale;
};

// Every thread changes its parameters, then waits, so that a shared copy cannot look private.
void k_arguments(uint64_t* out, Params p, uint64_t wide, float narrowed, uint8_t cut, const void* null) {
  const uint32_t t = threadIdx.x;
  uint64_t bad = null != nullptr || cut != 0x34u || __float_as_uint(narrowed) != 0x3dcccccdu;
  for (uint32_t i = 0; i < 40; i++) bad |= p.words[i] != i * i;
  p.scale += t;
  p.words[t % 40] = ~t;
  wide += t;
  __syncthreads();
  bad |= p.scale != 5u + t || p.words[t % 40] != ~t;
  out[blockIdx.x * blockDim.x + t] = bad ? ~0ull : wide * p.scale + p.from[0];
}

void arguments(uint64_t seed) {
  static uint64_t out[128];
  memset(out, 0, sizeof out);
  const uint32_t from = 9;
  Params p = {};
  for (uint32_t i = 0; i < 40; i++) p.words[i] = i * i;
  p.from = &from;
  p.scale = 5;
  const Params before = p;
  const Counted counted = {11};
  const double tenth = 0.1;
  conversions = 0;
  const cudaLaunchConfig_t c = config(2, 64);
  cudaLaunchKernelEx(&c, k_arguments, out, p, counted, tenth, 0x1234, nullptr);
  bool ok = true;
  for (uint32_t t = 0; t < 128; t++) ok &= out[t] == (0x10000000bull + t % 64) * (5u + t % 64) + 9u;
  expect("an argument", seed, ok);
  expect("the caller's own argument", seed, memcmp(&p, &before, sizeof p) == 0);
  expect("the number of conversions", seed, conversions == 1);
}

// ---- order: each launch reads all that the one before wrote, and the caller reads the last

void k_step(uint32_t* to, const uint32_t* from, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  to[i] = from[n - 1u - i] * 3u + 1u;
}

void order(uint64_t seed) {
  constexpr uint32_t n = 256;
  static uint32_t a[n], b[n];
  uint32_t want[n], next[n];
  for (uint32_t i = 0; i < n; i++) a[i] = want[i] = i;
  static char one, two;
  for (uint32_t s = 0; s < 6; s++) {
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t c = config(n / 32, 32, 0, at, s & 1u, reinterpret_cast<cudaStream_t>(s % 3 ? &one : &two));
    cudaLaunchKernelEx(&c, k_step, s & 1u ? a : b, s & 1u ? b : a, n);
    for (uint32_t i = 0; i < n; i++) next[i] = want[n - 1u - i] * 3u + 1u;
    memcpy(want, next, sizeof want);
    expect("the order", seed, memcmp(s & 1u ? a : b, want, sizeof want) == 0);
  }
}

// ---- attributes: accepted, without effect; the pointer is not read when none are counted

void k_count(uint32_t* out) { out[threadIdx.x]++; }

void attributes(uint64_t seed) {
  static uint32_t out[32];
  memset(out, 0, sizeof out);
  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributePriority;
  at[0].val.priority = -1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c = config(1, 32, 0, at, 2);
  cudaLaunchKernelEx(&c, k_count, out);
  c = config(1, 32, 0, at, 1);
  cudaLaunchKernelEx(&c, k_count, out);
  c = config(1, 32, 0, reinterpret_cast<cudaLaunchAttribute*>(uintptr_t(64)), 0);
  cudaLaunchKernelEx(&c, k_count, out);
  bool ok = true;
  for (uint32_t v : out) ok &= v == 3;
  expect("a launch with attributes", seed, ok);
}

// ---- refusals: a kernel that ran would print, and the message would not stand alone

void k_ran(int) { fputs("the kernel ran\n", stderr); }
void k_nested(const cudaLaunchConfig_t* c) {
  if (blockIdx.x == 1 && threadIdx.x == 5) cudaLaunchKernelEx(c, k_ran, 0);
}

int refuse(const char* mode) {
  // Behind a size, `_first` adds an empty block. run_grid has the words for the size too, but tells such a block before it. So
  // the size is told only if the configuration's own check of it is there.
  std::string name = mode;
  const bool first_of_two = name.size() > 6 && name.compare(name.size() - 6, 6, "_first") == 0;
  if (first_of_two) name.resize(name.size() - 6);
  const dim3 warp = first_of_two ? dim3(0) : dim3(32);
  const auto is = [&](const char* one) { return name == one; };
  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributePriority;
  at[1].id = cudaLaunchAttributeLaunchCompletionEvent;
  void (*kernel)(int) = k_ran;
  cudaLaunchConfig_t c = config(1, 32);
  const cudaLaunchConfig_t* given = &c;
  // A launch before, so that a message with that launch's last block shows.
  uint32_t before[32] = {};
  const cudaLaunchConfig_t first = config(dim3(1, 1, 3), 32);
  cudaLaunchKernelEx(&first, k_count, before);
  if (is("null_config")) given = nullptr;
  else if (is("null_kernel")) kernel = nullptr;
  else if (is("null_attributes")) c = config(1, 32, 0, nullptr, 1);
  else if (is("unknown_attribute")) c = config(1, 32, 0, at, 2);
  else if (is("empty_x")) c = config(dim3(0, 1, 1), warp);
  else if (is("empty_y")) c = config(dim3(1, 0, 1), warp);
  else if (is("empty_z")) c = config(dim3(1, 1, 0), warp);
  else if (is("grid_x")) c = config(dim3(0x80000000u, 1, 1), warp);
  else if (is("grid_y")) c = config(dim3(1, 65536, 1), warp);
  else if (is("grid_z")) c = config(dim3(1, 1, 65536), warp);
  else if (is("block_x")) c = config(1, first_of_two ? dim3(1056, 0) : dim3(1056));
  else if (is("block_y")) c = config(1, dim3(1, 1025));
  else if (is("block_z")) c = config(1, dim3(1, 1, 65));
  else if (is("block_product")) c = config(1, dim3(32, 32, 2));
  else if (is("block_x_0")) c = config(1, dim3(0, 1, 1));
  else if (is("block_y_0")) c = config(1, dim3(32, 0, 1));
  else if (is("block_z_0")) c = config(1, dim3(32, 1, 0));
  else if (is("smem_device")) c = config(1, 32, 101377);
  else if (is("smem_region")) c = config(1, 32, kSmem + 1);
  else if (is("nested") || is("nested_null")) {
    const cudaLaunchConfig_t outer = config(2, 32);
    return cudaLaunchKernelEx(&outer, k_nested, is("nested") ? &c : nullptr);
  } else return 2;
  return cudaLaunchKernelEx(given, kernel, 0);
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  if (argc != 2) return 2;
  if (strcmp(argv[1], "values")) return refuse(argv[1]);
  for (uint64_t seed : {1, 2, 3}) {
    emu::B.rng = seed;
    geometry(seed);
    shared(seed);
    arguments(seed);
    order(seed);
    attributes(seed);
  }
  if (all) printf("geometry, shared memory, arguments, order and attributes match with 3 seeds\n");
  return all ? 0 : 1;
}

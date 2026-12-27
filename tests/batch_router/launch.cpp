// Test-local copy of the row and entry indexing in K05's k_router_select. Kept routes are inputs, not computed.
// The reader (check.py) owns the expected bytes and the verdict.
#include <vector>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr uint32_t kSourceRows = 32, kRoutes = 32, kBlockRows = 8, kEntries = 32;

struct Row { uint32_t keep, id, weight; };
struct Case { uint32_t first, rows, entry_rows, fault; };
struct Ctl {
  uint8_t before[376];
  uint32_t active_routes;
  uint8_t after[132];
};
static_assert(sizeof(Row) == 12 && sizeof(Case) == 16);
static_assert(sizeof(Ctl) == 512 && offsetof(Ctl, active_routes) == 376);

alignas(128) thread_local uint32_t acc_s[kBlockRows + 1024];  // the launch uses 8 words, the rest is the emulator's guard

// The emulator has no atomicAdd. Its fibers share one host thread and switch only at barriers and warp instructions.
void add(uint32_t* at, uint32_t n) { *at += n; }

__global__ void select_rows(const Row* x, uint32_t* ids, uint32_t* weights, Ctl* ctl, Case c) {
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t local = blockIdx.x * kBlockRows + warp;
  const bool live = local < c.rows;
  uint32_t kept_n = 0;
  if (live) {
    const bool keep = (x[local].keep >> lane) & 1u;
    kept_n = (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, keep));
    ids[local * kRoutes + lane] = keep ? x[local].id + lane : 0xFFFFFFFFu;
    weights[local * kRoutes + lane] = keep ? x[local].weight + lane : 0u;
  }
  if (lane == 0) acc_s[warp] = kept_n;
  __syncthreads();
  if (c.entry_rows) {
    // The fault takes the row's place in its block for its place in the batch.
    if (lane == 0 && live) add(&ctl[(c.fault ? warp : local) / c.entry_rows].active_routes, kept_n);
  } else if (tid == 0) {
    uint32_t n = 0;
    for (uint32_t w = 0; w < kBlockRows; w++) n += acc_s[w];
    add(&ctl->active_routes, n);
  }
}

template <class T>
void receive(T* data, size_t n) {
  if (fread(data, sizeof(T), n, stdin) != n) emu::stop("short input");
}

template <class T>
void send(const std::vector<T>& data) {
  if (fwrite(data.data(), sizeof(T), data.size(), stdout) != data.size()) emu::stop("short output");
}

void launch(const Row* source, Case c) {
  if (c.rows == 0 || c.first + c.rows > kSourceRows) emu::stop("a window outside the source rows");
  // One row or control block of guard on each side.
  std::vector<uint32_t> ids((c.rows + 2) * kRoutes, 0xC7C7C7C7u), weights = ids;
  std::vector<Ctl> ctl(kEntries + 2);
  memset(ctl.data(), 0xC7, ctl.size() * sizeof(Ctl));
  for (uint32_t e = 0; e < kEntries; e++) ctl[1 + e].active_routes = 0;

  const Row* x = source + c.first;
  uint32_t *id = ids.data() + kRoutes, *weight = weights.data() + kRoutes;
  Ctl* entry = ctl.data() + 1;
  emu::run_grid((c.rows + kBlockRows - 1) / kBlockRows, kBlockRows * 32, kBlockRows * sizeof(uint32_t),
                [=] { select_rows(x, id, weight, entry, c); });
  send(ids);
  send(weights);
  send(ctl);
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(acc_s, sizeof acc_s);
  Row source[kSourceRows], before[kSourceRows];
  receive(source, kSourceRows);
  memcpy(before, source, sizeof source);
  Case c;
  while (fread(&c, sizeof c, 1, stdin) == 1) launch(source, c);
  if (!feof(stdin) || ferror(stdin)) emu::stop("input error");
  if (memcmp(before, source, sizeof source)) emu::stop("the source rows changed");
  return fflush(stdout) == 0 ? 0 : 1;
}

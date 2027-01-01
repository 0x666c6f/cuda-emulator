// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

constexpr auto legacy = CU_GET_PROC_ADDRESS_LEGACY_STREAM;
constexpr auto ptsz = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
static void* lookup(const char* name, int version, cuuint64_t flags) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(name, &fn, version, flags, &detail);
  std::printf("lookup %s %d %llu %d %d %d\n", name, version,
              static_cast<unsigned long long>(flags), status, detail, fn != nullptr);
  return fn;
}
using Legacy = CUresult (CUDAAPI *)(CUstream, CUcontext*);
using Modern = CUresult (CUDAAPI *)(CUstream, CUcontext*, CUgreenCtx*);

static void read_old(Legacy fn, const char* label, CUstream stream, CUcontext expected) {
  CUcontext ctx{};
  const auto status = fn(stream, &ctx);
  std::printf("old %s %d %d\n", label, status, ctx == expected);
}
static void read_new(Modern fn, const char* label, CUstream stream, CUcontext expected,
                     bool context_output = true, bool green_output = true) {
  CUcontext ctx{};
  const auto sentinel = reinterpret_cast<CUgreenCtx>(1);
  CUgreenCtx green = sentinel;
  const auto status = fn(stream, context_output ? &ctx : nullptr, green_output ? &green : nullptr);
  std::printf("new %s %d %d %d %d\n", label, status, ctx == expected,
              green == nullptr, green == sentinel);
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  lookup("cuStreamGetCtx", 9019, legacy);
  lookup("cuStreamGetCtx", 9019, ptsz);
  auto first = lookup("cuStreamGetCtx", 9020, legacy);
  auto first_ptsz = lookup("cuStreamGetCtx", 9020, ptsz);
  auto last = lookup("cuStreamGetCtx", 12049, legacy);
  auto modern = lookup("cuStreamGetCtx", 12050, legacy);
  auto modern_ptsz = lookup("cuStreamGetCtx", 12050, ptsz);
  auto latest = lookup("cuStreamGetCtx", 13000, 0);
  auto latest_ptsz = lookup("cuStreamGetCtx", 13000, ptsz);
  lookup("cuStreamGetCtx_v2", 12049, 0);
  auto v2 = lookup("cuStreamGetCtx_v2", 12050, 0);
  auto v2_ptsz = lookup("cuStreamGetCtx_v2", 12050, ptsz);
  std::printf("identity %d %d %d %d %d %d %d\n", first == last, first != modern,
              first != first_ptsz, modern == latest, modern_ptsz == latest_ptsz,
              v2 == modern, v2_ptsz == modern_ptsz);
  if (!first || !first_ptsz || !modern || !modern_ptsz || first == modern ||
      first_ptsz == modern_ptsz) return 2;
  const auto o = reinterpret_cast<Legacy>(first);
  const auto op = reinterpret_cast<Legacy>(first_ptsz);
  const auto n = reinterpret_cast<Modern>(modern);
  const auto np = reinterpret_cast<Modern>(modern_ptsz);
  CUstream stream{};
  if (cuStreamCreate(&stream, 0)) return 4;
  read_old(o, "legacy-default", nullptr, ctx);
  read_old(op, "per-thread-default", nullptr, ctx);
  read_old(op, "explicit-legacy", CU_STREAM_LEGACY, ctx);
  read_new(n, "legacy-default", nullptr, ctx);
  read_new(np, "per-thread-default", nullptr, ctx);
  read_new(np, "explicit-legacy", CU_STREAM_LEGACY, ctx);
  read_new(n, "context-only", stream, ctx, true, false);
  read_new(np, "green-only", stream, nullptr, false, true);
  CUcontext secondary{};
  if (cuCtxCreate(&secondary, nullptr, 0, dev)) return 4;
  read_old(o, "created-from-secondary", stream, ctx);
  read_new(np, "created-from-secondary", stream, ctx);
  read_new(np, "default-from-secondary", nullptr, secondary);
  if (cuCtxDestroy(secondary) || cuStreamDestroy(stream)) return 5;
  if (cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 3;
}

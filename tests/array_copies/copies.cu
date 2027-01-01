// SPDX-License-Identifier: Apache-2.0
// Copies to and from CUDA arrays: every function with right and wrong places, sizes, pitches, kinds and pointers. README.md has the commands
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

using Bytes = std::vector<unsigned char>;
constexpr size_t kRoom = 1 << 16;
static uint64_t digest(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
  return h;
}
static uint32_t seed;
static uint32_t draw(uint32_t n) { seed = seed * 1664525 + 1013904223; return (seed >> 8) % n; }

struct Shape { const char* name; cudaChannelFormatDesc desc; cudaExtent size; unsigned flags; };
static const Shape shapes[] = {
    {"line of bytes", cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned), {37, 0, 0}, 0},
    {"plane of float", cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat), {13, 7, 0}, 0},
    {"plane of half2", cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat), {21, 5, 0}, cudaArraySurfaceLoadStore},
    {"plane of int4", cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindSigned), {6, 9, 0}, cudaArrayTextureGather},
    {"volume of short", cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindUnsigned), {9, 5, 4}, 0},
    {"layers of uchar4", cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned), {8, 6, 3}, cudaArrayLayered},
    {"layers of a line", cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat), {11, 0, 4}, cudaArrayLayered},
    {"cube", cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned), {8, 8, 6}, cudaArrayCubemap}};

struct Array {
  const Shape& s;
  cudaArray_t at = nullptr;
  size_t unit, rows, slices;
  explicit Array(const Shape& s) : s(s), unit((s.desc.x + s.desc.y + s.desc.z + s.desc.w) / 8), rows(s.size.height ? s.size.height : 1), slices(s.size.depth ? s.size.depth : 1) { cudaMalloc3DArray(&at, &s.desc, s.size, s.flags); }
  ~Array() { cudaFreeArray(at); }
  size_t row() const { return s.size.width * unit; }
  void all(unsigned char* host, bool to) const {
    cudaMemcpy3DParms p{};
    const cudaPitchedPtr m = make_cudaPitchedPtr(host, row(), row(), rows);
    if (to) p.srcPtr = m, p.dstArray = at, p.kind = cudaMemcpyHostToDevice;
    else p.srcArray = at, p.dstPtr = m, p.kind = cudaMemcpyDeviceToHost;
    p.extent = make_cudaExtent(s.size.width, rows, slices);
    if (const int e = cudaMemcpy3D(&p)) printf("cudaMemcpy3D: %d\n", e), exit(1);
  }
  size_t bytes() const { return row() * rows * slices; }
};

static unsigned char *host, *device;
static cudaStream_t stream;
static uint64_t sum;
static int errors[1000], count;
static bool speak;

template <class Call>
static void one(const Array& a, const Array* b, const char* what, Call call) {  // a is written or read, b only read
  Bytes before(a.bytes()), after(a.bytes()), other(kRoom);
  for (size_t i = 0; i < before.size(); i++) before[i] = i * 7 + 1;
  a.all(before.data(), true);
  if (b) {
    Bytes t(b->bytes());
    for (size_t i = 0; i < t.size(); i++) t[i] = i * 13 + 5;
    b->all(t.data(), true);
  }
  for (size_t i = 0; i < kRoom; i++) host[i] = other[i] = i * 11 + 3 + (i >> 8);
  cudaMemcpy(device, other.data(), kRoom, cudaMemcpyHostToDevice);
  const int e = call(), last = cudaGetLastError();
  cudaStreamSynchronize(stream);
  a.all(after.data(), false);
  Bytes got(kRoom);
  cudaMemcpy(got.data(), device, kRoom, cudaMemcpyDeviceToHost);
  const uint64_t d[] = {digest(after.data(), after.size()), digest(host, kRoom), digest(got.data(), kRoom), uint64_t(e), uint64_t(last)};
  sum = (sum ^ digest(d, sizeof d)) * 1099511628211ull;
  errors[e]++, count++;
  if (speak) printf("  %s %s: error %d %d, array %s %016llx, host %s %016llx, device %s %016llx\n", a.s.name, what, e, last, after == before ? "same" : "new", (unsigned long long)d[0],
                    memcmp(host, other.data(), kRoom) ? "new" : "same", (unsigned long long)d[1], got == other ? "same" : "new", (unsigned long long)d[2]);
}
static size_t pick(size_t good, size_t most, size_t unit) {  // mostly what fits, and what is just beside it
  switch (draw(8)) {
    case 0: return 0;
    case 1: return most;
    case 2: return most + unit;
    case 3: return draw(uint32_t(most) + 2);
    default: return most > good ? draw(uint32_t((most - good) / unit) + 1) * unit : 0;
  }
}
static size_t size(size_t most, size_t unit) {
  switch (draw(8)) {
    case 0: return 0;
    case 1: return most;
    case 2: return most + unit;
    case 3: return draw(uint32_t(most) + 2);
    default: return (draw(uint32_t(most / unit)) + 1) * unit;
  }
}

template <class Call>
static void many(const char* name, int cases, Call call) {
  sum = 0, count = 0;
  memset(errors, 0, sizeof errors);
  seed = 5;
  if (speak) printf("%s\n", name);
  for (const Shape& s : shapes) {
    Array a(s);
    for (int i = 0; i < cases; i++) call(a);
  }
  printf("%s: %d cases, %016llx, errors", name, count, (unsigned long long)sum);
  for (int e = 0; e < 1000; e++)
    if (errors[e]) printf(" %d: %d", e, errors[e]);
  printf("\n");
}

int main(int argc, char** argv) {
  speak = argc > 1;
  cudaMallocHost(&host, kRoom);
  cudaMalloc(&device, kRoom);
  cudaStreamCreate(&stream);
  const cudaMemcpyKind kinds[] = {cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault, cudaMemcpyKind(5), cudaMemcpyKind(-1)};
  char what[256];
  struct Case { size_t x, y, w, h, pitch, at; cudaMemcpyKind kind; bool gpu, null; cudaStream_t s; };
  const auto plane = [&](const Array& a, bool to) {
    Case c;
    c.w = size(a.row(), a.unit), c.h = size(a.rows, 1), c.x = pick(c.w, a.row(), a.unit), c.y = pick(c.h, a.rows, 1);
    const size_t pitches[] = {0, c.w, c.w + 3, a.row(), 256, c.w ? c.w - 1 : 0, 64, 100};
    c.pitch = pitches[draw(8)], c.at = draw(4) ? 0 : draw(300), c.gpu = draw(2), c.null = !draw(40);
    c.kind = draw(8) ? (draw(3) ? (to ? (c.gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice) : (c.gpu ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)) : cudaMemcpyDefault) : kinds[draw(7)];
    const cudaStream_t streams[] = {nullptr, stream, cudaStreamPerThread};
    c.s = streams[draw(3)];
    snprintf(what, sizeof what, "at %zu %zu, %zu x %zu, pitch %zu, memory %d + %zu, kind %d, null %d", c.x, c.y, c.w, c.h, c.pitch, c.gpu, c.at, int(c.kind), c.null);
    return c;
  };
  const int n = 150;
  many("cudaMemcpy2DToArray", n, [&](const Array& a) { const Case c = plane(a, true); one(a, nullptr, what, [&] { return cudaMemcpy2DToArray(a.at, c.x, c.y, c.null ? nullptr : (c.gpu ? device : host) + c.at, c.pitch, c.w, c.h, c.kind); }); });
  many("cudaMemcpy2DFromArray", n, [&](const Array& a) { const Case c = plane(a, false); one(a, nullptr, what, [&] { return cudaMemcpy2DFromArray(c.null ? nullptr : (c.gpu ? device : host) + c.at, c.pitch, a.at, c.x, c.y, c.w, c.h, c.kind); }); });
  many("cudaMemcpy2DToArrayAsync", n, [&](const Array& a) { const Case c = plane(a, true); one(a, nullptr, what, [&] { return cudaMemcpy2DToArrayAsync(a.at, c.x, c.y, c.null ? nullptr : (c.gpu ? device : host) + c.at, c.pitch, c.w, c.h, c.kind, c.s); }); });
  many("cudaMemcpy2DFromArrayAsync", n, [&](const Array& a) { const Case c = plane(a, false); one(a, nullptr, what, [&] { return cudaMemcpy2DFromArrayAsync(c.null ? nullptr : (c.gpu ? device : host) + c.at, c.pitch, a.at, c.x, c.y, c.w, c.h, c.kind, c.s); }); });
  const auto line = [&](const Array& a, bool to) {  // a number of bytes that runs over the rows
    Case c = plane(a, to);
    c.w = size(a.row() * a.rows, a.unit);
    if (draw(3)) c.x = draw(uint32_t(a.s.size.width)) * a.unit, c.y = draw(uint32_t(a.rows)), c.w = (draw(uint32_t(a.s.size.width * a.rows - c.y * a.s.size.width - c.x / a.unit)) + 1) * a.unit;
    snprintf(what, sizeof what, "at %zu %zu, %zu bytes, memory %d + %zu, kind %d, null %d", c.x, c.y, c.w, c.gpu, c.at, int(c.kind), c.null);
    return c;
  };
  many("cudaMemcpyToArray", n, [&](const Array& a) { const Case c = line(a, true); one(a, nullptr, what, [&] { return cudaMemcpyToArray(a.at, c.x, c.y, c.null ? nullptr : (c.gpu ? device : host) + c.at, c.w, c.kind); }); });
  many("cudaMemcpyFromArray", n, [&](const Array& a) { const Case c = line(a, false); one(a, nullptr, what, [&] { return cudaMemcpyFromArray(c.null ? nullptr : (c.gpu ? device : host) + c.at, a.at, c.x, c.y, c.w, c.kind); }); });
  many("cudaMemcpyToArrayAsync", n, [&](const Array& a) { const Case c = line(a, true); one(a, nullptr, what, [&] { return cudaMemcpyToArrayAsync(a.at, c.x, c.y, c.null ? nullptr : (c.gpu ? device : host) + c.at, c.w, c.kind, c.s); }); });
  many("cudaMemcpyFromArrayAsync", n, [&](const Array& a) { const Case c = line(a, false); one(a, nullptr, what, [&] { return cudaMemcpyFromArrayAsync(c.null ? nullptr : (c.gpu ? device : host) + c.at, a.at, c.x, c.y, c.w, c.kind, c.s); }); });
  for (int flat = 0; flat < 2; flat++)
    many(flat ? "cudaMemcpyArrayToArray" : "cudaMemcpy2DArrayToArray", 2 * n, [&](const Array& a) {
      const Array b(draw(3) ? a.s : shapes[draw(8)]);
      Case c = flat ? line(a, true) : plane(a, true);
      const size_t w = flat ? 1 : c.w, x = pick(w, b.row(), b.unit), y = pick(flat ? 1 : c.h, b.rows, 1);
      c.kind = draw(6) ? cudaMemcpyDeviceToDevice : kinds[draw(7)];
      snprintf(what + strlen(what), sizeof what - strlen(what), ", from %s at %zu %zu, kind %d", b.s.name, x, y, int(c.kind));
      one(a, &b, what, [&] { return flat ? cudaMemcpyArrayToArray(a.at, c.x, c.y, b.at, x, y, c.w, c.kind) : cudaMemcpy2DArrayToArray(a.at, c.x, c.y, b.at, x, y, c.w, c.h, c.kind); });
    });
  {  // the same array on both sides, and arrays that are none
    Array a(shapes[1]);
    const auto say = [&](const char* name, int e) { printf("%s: %d, last %d\n", name, e, int(cudaGetLastError())); };
    say("no array to", cudaMemcpy2DToArray(nullptr, 0, 0, host, 64, 4, 1, cudaMemcpyHostToDevice));
    say("no array from", cudaMemcpy2DFromArray(host, 64, nullptr, 0, 0, 4, 1, cudaMemcpyDeviceToHost));
    say("no array and nothing to copy", cudaMemcpy2DToArray(nullptr, 0, 0, host, 64, 0, 0, cudaMemcpyHostToDevice));
    say("no array between", cudaMemcpy2DArrayToArray(a.at, 0, 0, nullptr, 0, 0, 4, 1));
    say("no array in a line", cudaMemcpyToArray(nullptr, 0, 0, host, 4, cudaMemcpyHostToDevice));
    cudaChannelFormatDesc d{};
    for (const Shape& s : shapes) {
      Array b(s);
      const int e = cudaGetChannelDesc(&d, b.at);
      printf("format of %s: %d, %d %d %d %d %d\n", s.name, e, d.x, d.y, d.z, d.w, int(d.f));
    }
    say("format to nowhere", cudaGetChannelDesc(nullptr, a.at));
    say("format of no array", cudaGetChannelDesc(&d, nullptr));
  }
}

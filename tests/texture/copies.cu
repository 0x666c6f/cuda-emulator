// cudaMemcpy3D between CUDA arrays and pitched memory: in which unit a position on the memory side counts, what of a row must fit in the
// pitch, and what is written. One line for each copy: its number, its name, the error and a digest of the whole target, with what the copy
// must leave alone. On a GB10 this makes copies.txt; CTest compares the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_TEXTURES
#endif
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

typedef std::vector<unsigned char> Bytes;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
struct Layout {
  const char* name;
  size_t w, h, d; // as cudaMalloc3DArray has them
  unsigned flags;
};
const Layout kLayouts[] = {{"1d", 11, 0, 0, 0},
                           {"2d", 9, 7, 0, 0},
                           {"3d", 9, 6, 5, 0},
                           {"1dlayered", 13, 0, 6, cudaArrayLayered},
                           {"2dlayered", 9, 6, 5, cudaArrayLayered},
                           {"cube", 9, 9, 6, cudaArrayCubemap},
                           {"cubelayered", 9, 9, 12, cudaArrayCubemap | cudaArrayLayered}};
static size_t some(size_t n) { return n ? n : 1; }

/* Memory of `slices` slices with `rows` rows, on the host or the device, with 4096 more bytes at both ends. */
constexpr size_t kSpare = 4096;
struct Memory {
  bool device;
  size_t bytes;
  unsigned char* at;
  Bytes host;
  Memory(bool on_device, size_t n, unsigned seed) : device(on_device), bytes(n + 2 * kSpare), at(0), host(bytes) {
    for (size_t i = 0; i < bytes; i++) seed = seed * 1103515245u + 12345u, host[i] = (unsigned char)(seed >> 16);
    if (device) {
      ok(cudaMalloc((void**)&at, bytes), "cudaMalloc");
      ok(cudaMemcpy(at, host.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    }
  }
  unsigned char* start() { return (device ? at : host.data()) + kSpare; }
  Bytes all() {
    Bytes b = host;
    if (device) ok(cudaMemcpy(b.data(), at, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    return b;
  }
  ~Memory() {
    if (at) ok(cudaFree(at), "cudaFree");
  }
};
struct Array {
  Layout l;
  size_t texel;
  cudaArray_t at;
  Array(const Layout& of, int bytes, unsigned seed) : l(of), texel(bytes), at(0) {
    const int bits = bytes > 4 ? 32 : 8 * bytes;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(bits, bytes > 4 ? bits : 0, bytes > 8 ? bits : 0, bytes > 8 ? bits : 0, cudaChannelFormatKindUnsigned);
    ok(cudaMalloc3DArray(&at, &c, make_cudaExtent(l.w, l.h, l.d), l.flags), "cudaMalloc3DArray");
    Bytes b(size());
    for (size_t i = 0; i < b.size(); i++) seed = seed * 1103515245u + 12345u, b[i] = (unsigned char)(seed >> 16);
    whole(b.data(), true);
  }
  size_t size() const { return l.w * some(l.h) * some(l.d) * texel; }
  void whole(unsigned char* memory, bool in) { // no position, no padding
    cudaMemcpy3DParms p;
    memset(&p, 0, sizeof p);
    const cudaPitchedPtr m = make_cudaPitchedPtr(memory, l.w * texel, l.w, some(l.h));
    p.extent = make_cudaExtent(l.w, some(l.h), some(l.d)), p.kind = in ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    if (in) p.srcPtr = m, p.dstArray = at;
    else p.srcArray = at, p.dstPtr = m;
    ok(cudaMemcpy3D(&p), "cudaMemcpy3D of all");
  }
  Bytes all() {
    Bytes b(size());
    whole(b.data(), false);
    return b;
  }
  ~Array() { ok(cudaFreeArray(at), "cudaFreeArray"); }
};
static unsigned long long digest(const Bytes& b) {
  unsigned long long h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < b.size(); i++) h = (h ^ b[i]) * 0x100000001B3ull;
  return h;
}

static int number = 0;
struct Part {
  cudaPos memory, array;
  cudaExtent extent;
  size_t pitch, rows; // of the memory
};
/* way: 0 host to array, 1 device to array, 2 array to host, 3 array to device */
static void copy(const Layout& l, int bytes, int way, const char* name, const Part& c, int kind = -1) {
  Array array(l, bytes, 7);
  Memory memory(way & 1, c.pitch * some(c.rows) * 16, 99);
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  const cudaPitchedPtr m = make_cudaPitchedPtr(memory.start(), c.pitch, c.pitch / bytes, c.rows);
  if (way < 2) p.srcPtr = m, p.srcPos = c.memory, p.dstArray = array.at, p.dstPos = c.array;
  else p.srcArray = array.at, p.srcPos = c.array, p.dstPtr = m, p.dstPos = c.memory;
  p.extent = c.extent;
  p.kind = way == 0 ? cudaMemcpyHostToDevice : way == 2 ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
  if (kind >= 0) p.kind = (cudaMemcpyKind)kind;
  const cudaError_t e = cudaMemcpy3D(&p);
  const char* const ways[] = {"host-in", "device-in", "host-out", "device-out"};
  const Bytes in_array = array.all(), in_memory = memory.all(); // the source too: it must stay
  printf("%d %s/%d/%s/%s %d %016llx %016llx\n", number++, l.name, bytes, ways[way], name, (int)e, digest(in_array), digest(in_memory));
}

int main() {
  const int sizes[] = {1, 2, 4, 8, 16};
  char name[80];
  for (const Layout& l : kLayouts)
    for (const int bytes : sizes)
      for (int way = 0; way < 4; way++) {
        const size_t h = l.h ? 3 : 1, d = l.d ? 2 : 1;
        for (size_t x = 0; x < 4; x++) { // a wide pitch
          const Part c = {make_cudaPos(x, 1, 1), make_cudaPos(2, l.h ? 1 : 0, l.d ? 2 : 0), make_cudaExtent(5, h, d), 12 * (size_t)bytes + (way & 1 ? 32 : 19), h + 2};
          snprintf(name, sizeof name, "x%d", (int)x);
          copy(l, bytes, way, name, c);
        }
        const Part flat = {make_cudaPos(3, 0, 0), make_cudaPos(1, 0, 0), make_cudaExtent(4, 1, 1), 0, 1};
        const size_t fits[] = {0, 1, 4 * (size_t)bytes - 1, 4 * (size_t)bytes, 3 + 4 * (size_t)bytes - 1, 3 + 4 * (size_t)bytes, 7 * (size_t)bytes - 1, 7 * (size_t)bytes};
        for (int f = 0; f < 8; f++) // one row, and a pitch around what the row needs in bytes and in texels
          for (int tall = 0; tall < 2; tall++) {
            Part c = flat;
            c.pitch = fits[f];
            if (tall) {
              if (!l.h) continue;
              c.extent.height = 2, c.rows = 2;
            }
            snprintf(name, sizeof name, "pitch%d%s", f, tall ? "tall" : "");
            copy(l, bytes, way, name, c);
          }
      }
  for (const Layout& l : kLayouts) // several slices: the rows of one in memory, no pitch, and what `kind` does not say or says wrong
    if (l.d)
      for (int way = 0; way < 4; way++) {
        const size_t h = l.h ? 2 : 1;
        for (size_t rows = 0; rows < 5; rows++)
          for (size_t y = 0; y < 2; y++) {
            const Part c = {make_cudaPos(1, y, 1), make_cudaPos(2, 0, 1), make_cudaExtent(3, h, 3), 24, rows};
            snprintf(name, sizeof name, "rows%d/y%d", (int)rows, (int)y);
            copy(l, 2, way, name, c);
          }
        for (size_t pitch = 0; pitch < 10; pitch++) {
          const Part c = {make_cudaPos(1, 0, 0), make_cudaPos(2, 0, 1), make_cudaExtent(3, 1, 2), pitch, 1};
          snprintf(name, sizeof name, "slices/pitch%d", (int)pitch);
          copy(l, 2, way, name, c);
        }
        const Part c = {make_cudaPos(1, 0, 1), make_cudaPos(2, 0, 1), make_cudaExtent(3, h, 3), 24, 4};
        copy(l, 2, way, "kind-default", c, cudaMemcpyDefault);
        copy(l, 2, way, "kind-other", c, way < 2 ? (way ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice) : way == 3 ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice);
      }
  for (int way = 0; way < 4; way++) // one slice, not the first
    for (size_t rows = 0; rows < 5; rows++)
      for (size_t y = 0; y < 2; y++)
        for (size_t z = 0; z < 2; z++) {
          const Part c = {make_cudaPos(1, y, z), make_cudaPos(2, 1, 0), make_cudaExtent(3, 2, 1), 24, rows};
          snprintf(name, sizeof name, "one/rows%d/y%d/z%d", (int)rows, (int)y, (int)z);
          copy(kLayouts[1], 2, way, name, c);
        }
  for (int way = 0; way < 4; way++) // one row, without a pitch, not the first
    for (size_t rows = 0; rows < 3; rows++)
      for (size_t y = 0; y < 2; y++)
        for (size_t z = 0; z < 2; z++)
          for (size_t x = 0; x < 2; x++) {
            const Part c = {make_cudaPos(x, y, z), make_cudaPos(2, 1, 0), make_cudaExtent(3, 1, 1), 0, rows};
            snprintf(name, sizeof name, "row/rows%d/x%d/y%d/z%d", (int)rows, (int)x, (int)y, (int)z);
            copy(kLayouts[1], 4, way, name, c);
          }
  for (const int bytes : sizes) // from array to array: both count texels
    for (size_t x = 0; x < 4; x++) {
      Array from(kLayouts[1], bytes, 3), to(kLayouts[2], bytes, 5);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcArray = from.at, p.srcPos = make_cudaPos(x, 2, 0), p.dstArray = to.at, p.dstPos = make_cudaPos(3 - x, 1, 2), p.extent = make_cudaExtent(4, 3, 1), p.kind = cudaMemcpyDeviceToDevice;
      const cudaError_t e = cudaMemcpy3D(&p);
      const Bytes a = from.all(), b = to.all();
      printf("%d arrays/%d/x%d %d %016llx %016llx\n", number++, bytes, (int)x, (int)e, digest(b), digest(a));
    }
  return 0;
}

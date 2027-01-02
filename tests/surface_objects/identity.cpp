// SPDX-License-Identifier: Apache-2.0
// The runtime's surface objects and those of emu::surface_objects, which the driver's functions use, are one set
// (a GB10 shares them between cudaCreateSurfaceObject and cuSurfObjectCreate, gpuq gate 2709). Each line: what one side
// made and the other saw.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#include "surface.h"
#include "surface_objects.h"

static cudaResourceDesc over(cudaArray_t a) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  return r;
}
static bool same(const cudaResourceDesc& a, const cudaResourceDesc& b) { return !memcmp(&a, &b, sizeof a); }

int main() {
  const cudaChannelFormatDesc d = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t a, b;
  cudaMallocArray(&a, &d, 16, 4, cudaArraySurfaceLoadStore);
  cudaMallocArray(&b, &d, 16, 4, cudaArraySurfaceLoadStore);
  cudaResourceDesc ra = over(a), rb = over(b), back;

  // runtime -> table
  cudaSurfaceObject_t s = 0;
  const int made = cudaCreateSurfaceObject(&s, &ra);
  memset(&back, 7, sizeof back);
  const int seen = emu::surface_objects::resource(&back, s);
  printf("runtime made %d, table sees %d, same %d\n", made, seen, same(back, ra));
  // table -> runtime, and a kernel writes through it
  cudaSurfaceObject_t t = 0;
  const int made2 = emu::surface_objects::create(&t, &rb);
  memset(&back, 7, sizeof back);
  const int seen2 = cudaGetSurfaceObjectResourceDesc(&back, t);
  static char shared[4096];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(1), dim3(16), 0, [=] { surf2Dwrite(0x1000u + threadIdx.x, t, threadIdx.x * 4, 2); });
  unsigned row[16] = {};
  cudaMemcpy3DParms p{};
  p.srcArray = b, p.srcPos = make_cudaPos(0, 2, 0), p.dstPtr = make_cudaPitchedPtr(row, sizeof row, 16, 1), p.extent = make_cudaExtent(16, 1, 1), p.kind = cudaMemcpyDeviceToHost;
  const int copied = cudaMemcpy3D(&p);
  printf("table made %d, runtime sees %d, same %d, names differ %d, kernel wrote %d %x %x\n", made2, seen2, same(back, rb), s != t, copied, row[0], row[15]);
  // destroyed on one side is gone on the other
  const int gone1 = cudaDestroySurfaceObject(s), after1 = emu::surface_objects::resource(&back, s);
  const int gone2 = emu::surface_objects::destroy(t), after2 = cudaGetSurfaceObjectResourceDesc(&back, t);
  printf("runtime destroyed %d, table asks %d; table destroyed %d, runtime asks %d, last %d\n", gone1, after1, gone2, after2, int(cudaGetLastError()));
  // the table records no error of its own
  const int bad = emu::surface_objects::create(&s, nullptr);
  printf("table refuses %d, last %d\n", bad, int(cudaGetLastError()));
}

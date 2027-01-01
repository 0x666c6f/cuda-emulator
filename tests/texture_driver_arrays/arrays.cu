// The arrays of the driver: cuArrayCreate, cuArray3DCreate, cuArrayGetDescriptor, cuArray3DGetDescriptor, cuArrayDestroy, cuArrayGetPlane,
// the copies between arrays and host or device memory (cuMemcpyHtoA, cuMemcpyAtoH, cuMemcpyDtoA, cuMemcpyAtoD, cuMemcpyAtoA and the two
// of a stream), and the mipmapped arrays (cuMipmappedArrayCreate, cuMipmappedArrayGetLevel, cuMipmappedArrayDestroy), also over the arrays of
// the runtime. A line has its number, its name and what the calls answer. Sparse and deferred-mapping arrays and the normalized formats of
// the driver, which a GB10 makes, are not asked here: the emulator refuses them (see README.md).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#ifndef LEVEL_DESTROY
#define LEVEL_DESTROY(a) cuArrayDestroy(a) // replay.cpp may destroy a level another way
#endif

static int line = 0;
static const int kFormats[] = {CU_AD_FORMAT_UNSIGNED_INT8, CU_AD_FORMAT_UNSIGNED_INT16, CU_AD_FORMAT_UNSIGNED_INT32, CU_AD_FORMAT_SIGNED_INT8,
                               CU_AD_FORMAT_SIGNED_INT16, CU_AD_FORMAT_SIGNED_INT32, CU_AD_FORMAT_HALF, CU_AD_FORMAT_FLOAT};

static void describe(const char* what, CUarray a) {
  CUDA_ARRAY_DESCRIPTOR d;
  memset(&d, 0x5a, sizeof d);
  const int e = (int)cuArrayGetDescriptor(&d, a);
  printf("%d %s descriptor %d %zu %zu %d %u\n", line++, what, e, d.Width, d.Height, (int)d.Format, d.NumChannels);
  CUDA_ARRAY3D_DESCRIPTOR d3;
  memset(&d3, 0x5a, sizeof d3);
  const int f = (int)cuArray3DGetDescriptor(&d3, a);
  printf("%d %s descriptor3d %d %zu %zu %zu %d %u flags %u\n", line++, what, f, d3.Width, d3.Height, d3.Depth, (int)d3.Format, d3.NumChannels, d3.Flags);
  cudaChannelFormatDesc c;
  cudaExtent x;
  unsigned flags = 0x5a5a;
  memset(&c, 0x5a, sizeof c);
  memset(&x, 0x5a, sizeof x);
  const int g = (int)cudaArrayGetInfo(&c, &x, &flags, (cudaArray_t)a);
  printf("%d %s runtime_info %d %d,%d,%d,%d,%d %zu %zu %zu flags %u\n", line++, what, g, c.x, c.y, c.z, c.w, (int)c.f, x.width, x.height, x.depth, flags);
}
static unsigned long long digest(const void* p, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)p)[i]) * 0x100000001b3ull;
  return h;
}

int main() {
  cuInit(0);
  cudaFree(0);
  // 1D and 2D arrays of every format and 1 to 4 channels
  for (int f : kFormats)
    for (unsigned ch = 1; ch <= 4; ch++)
      for (size_t h : {(size_t)0, (size_t)5}) {
        CUDA_ARRAY_DESCRIPTOR d;
        memset(&d, 0, sizeof d);
        d.Width = 6, d.Height = h, d.Format = (CUarray_format)f, d.NumChannels = ch;
        CUarray a = (CUarray)0x5a5a;
        const int e = (int)cuArrayCreate(&a, &d);
        printf("%d create_%x_%u_h%zu %d\n", line++, f, ch, h, e);
        if (e) continue;
        if (ch == 2 || f == CU_AD_FORMAT_FLOAT) {
          char name[48];
          snprintf(name, sizeof name, "create_%x_%u_h%zu", f, ch, h);
          describe(name, a);
        }
        cuArrayDestroy(a);
      }
  // what cuArrayCreate refuses
  {
    const size_t sizes[][2] = {{0, 0}, {0, 5}, {6, 0}, {65537, 0}, {131072, 0}, {131073, 0}, {6, 65536}, {6, 65537}};
    for (const auto& s : sizes) {
      CUDA_ARRAY_DESCRIPTOR d;
      memset(&d, 0, sizeof d);
      d.Width = s[0], d.Height = s[1], d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1;
      CUarray a = (CUarray)0x5a5a;
      const int e = (int)cuArrayCreate(&a, &d);
      printf("%d size_%zu_%zu %d written %d\n", line++, s[0], s[1], e, a != (CUarray)0x5a5a);
      if (!e) cuArrayDestroy(a);
    }
    for (int f : {0, 4, 0x7f, (int)CU_AD_FORMAT_NV12}) {
      CUDA_ARRAY_DESCRIPTOR d;
      memset(&d, 0, sizeof d);
      d.Width = 6, d.Height = 4, d.Format = (CUarray_format)f, d.NumChannels = 1;
      CUarray a;
      const int e = (int)cuArrayCreate(&a, &d);
      printf("%d format_%x %d\n", line++, f, e);
      if (!e) cuArrayDestroy(a);
    }
    for (unsigned ch : {0u, 5u, 8u}) {
      CUDA_ARRAY_DESCRIPTOR d;
      memset(&d, 0, sizeof d);
      d.Width = 6, d.Height = 4, d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = ch;
      CUarray a;
      const int e = (int)cuArrayCreate(&a, &d);
      printf("%d channels_%u %d\n", line++, ch, e);
      if (!e) cuArrayDestroy(a);
    }
    CUDA_ARRAY_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    d.Width = 6, d.Height = 4, d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1;
    CUarray a;
    printf("%d create_null_handle %d\n", line++, (int)cuArrayCreate(nullptr, &d));
    printf("%d create_null_descriptor %d\n", line++, (int)cuArrayCreate(&a, nullptr));
  }
  // 3D arrays and their flags
  {
    const unsigned flags[] = {0, CUDA_ARRAY3D_LAYERED, CUDA_ARRAY3D_SURFACE_LDST, CUDA_ARRAY3D_CUBEMAP, CUDA_ARRAY3D_CUBEMAP | CUDA_ARRAY3D_LAYERED,
                              CUDA_ARRAY3D_TEXTURE_GATHER, CUDA_ARRAY3D_DEPTH_TEXTURE, CUDA_ARRAY3D_COLOR_ATTACHMENT,
                              CUDA_ARRAY3D_VIDEO_ENCODE_DECODE, 0x200, 0x400};
    const size_t shapes[][3] = {{8, 0, 0}, {8, 8, 0}, {8, 8, 6}, {8, 8, 12}, {8, 4, 6}, {8, 0, 3}};
    for (unsigned fl : flags)
      for (const auto& s : shapes) {
        CUDA_ARRAY3D_DESCRIPTOR d;
        memset(&d, 0, sizeof d);
        d.Width = s[0], d.Height = s[1], d.Depth = s[2], d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1, d.Flags = fl;
        CUarray a = (CUarray)0x5a5a;
        const int e = (int)cuArray3DCreate(&a, &d);
        printf("%d create3d_%x_%zu_%zu_%zu %d\n", line++, fl, s[0], s[1], s[2], e);
        if (e) continue;
        char name[48];
        snprintf(name, sizeof name, "create3d_%x_%zu_%zu_%zu", fl, s[0], s[1], s[2]);
        describe(name, a);
        cuArrayDestroy(a);
      }
    CUDA_ARRAY3D_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    d.Width = 8, d.Height = 8, d.Depth = 8, d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1;
    CUarray a;
    printf("%d create3d_null_handle %d\n", line++, (int)cuArray3DCreate(nullptr, &d));
    printf("%d create3d_null_descriptor %d\n", line++, (int)cuArray3DCreate(&a, nullptr));
  }
  // the arrays of the runtime, read by the driver, and the driver's by the runtime
  {
    const cudaChannelFormatDesc c = cudaCreateChannelDesc<short2>();
    cudaArray_t r;
    cudaMalloc3DArray(&r, &c, make_cudaExtent(7, 3, 2), cudaArrayLayered | cudaArraySurfaceLoadStore);
    describe("runtime_layered", (CUarray)r);
    printf("%d runtime_destroyed_by_driver %d\n", line++, (int)cuArrayDestroy((CUarray)r));
    CUDA_ARRAY_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    d.Width = 6, d.Height = 4, d.Format = CU_AD_FORMAT_UNSIGNED_INT8, d.NumChannels = 4;
    CUarray a;
    cuArrayCreate(&a, &d);
    printf("%d driver_freed_by_runtime %d\n", line++, (int)cudaFreeArray((cudaArray_t)a));
    printf("%d destroy_null %d\n", line++, (int)cuArrayDestroy(nullptr));
    CUDA_ARRAY_DESCRIPTOR back;
    printf("%d descriptor_null %d\n", line++, (int)cuArrayGetDescriptor(nullptr, a));
    printf("%d descriptor_of_null %d\n", line++, (int)cuArrayGetDescriptor(&back, nullptr));
  }
  // copies
  {
    unsigned char host[512], back[512];
    for (int i = 0; i < 512; i++) host[i] = (unsigned char)(i * 37 + 11);
    CUdeviceptr dev;
    cuMemAlloc(&dev, 512);
    cuMemcpyHtoD(dev, host, 512);
    CUDA_ARRAY_DESCRIPTOR d1;
    memset(&d1, 0, sizeof d1);
    d1.Width = 64, d1.Height = 0, d1.Format = CU_AD_FORMAT_UNSIGNED_INT16, d1.NumChannels = 2; // 256 bytes
    CUarray one, other;
    cuArrayCreate(&one, &d1);
    cuArrayCreate(&other, &d1);
    CUDA_ARRAY_DESCRIPTOR d2 = d1;
    d2.Width = 8, d2.Height = 4; // 8 x 4 texels of 4 bytes
    CUarray two;
    cuArrayCreate(&two, &d2);
    const size_t cases[][2] = {{0, 256}, {4, 252}, {3, 4}, {2, 8}, {252, 4}, {0, 0}, {256, 0}, {0, 257}, {256, 4}, {1, 1}};
    for (const auto& c : cases) {
      memset(back, 0, sizeof back);
      cuMemcpyHtoA(one, 0, host + 256, 256); // a known content first
      const int e = (int)cuMemcpyHtoA(one, c[0], host, c[1]);
      cuMemcpyAtoH(back, one, 0, 256);
      printf("%d htoa_%zu_%zu %d %016llx\n", line++, c[0], c[1], e, digest(back, 256));
      memset(back, 0, sizeof back);
      const int f = (int)cuMemcpyAtoH(back, one, c[0], c[1]);
      printf("%d atoh_%zu_%zu %d %016llx\n", line++, c[0], c[1], f, digest(back, 256));
      cuMemcpyHtoD(dev + 256, host + 256, 256);
      const int g = (int)cuMemcpyAtoD(dev + 256, one, c[0], c[1]);
      cuMemcpyDtoH(back, dev + 256, 256);
      printf("%d atod_%zu_%zu %d %016llx\n", line++, c[0], c[1], g, digest(back, 256));
      cuMemcpyHtoA(other, 0, host + 256, 256);
      const int h = (int)cuMemcpyDtoA(other, c[0], dev, c[1]);
      cuMemcpyAtoH(back, other, 0, 256);
      printf("%d dtoa_%zu_%zu %d %016llx\n", line++, c[0], c[1], h, digest(back, 256));
      cuMemcpyHtoA(other, 0, host + 256, 256);
      cuMemcpyHtoA(one, 0, host, 256);
      const int k = (int)cuMemcpyAtoA(other, c[0], one, 256 - c[0] - (c[1] > 256 - c[0] ? 0 : 256 - c[0] - c[1]), c[1]);
      cuMemcpyAtoH(back, other, 0, 256);
      printf("%d atoa_%zu_%zu %d %016llx\n", line++, c[0], c[1], k, digest(back, 256));
    }
    // a 2D array: the copies of bytes take its first row only
    for (const size_t c : {(size_t)0, (size_t)16, (size_t)32, (size_t)36}) {
      memset(back, 0, sizeof back);
      const int e = (int)cuMemcpyHtoA(two, c, host, 4);
      const int f = (int)cuMemcpyAtoH(back, two, c, 4);
      printf("%d two_d_%zu %d %d %02x%02x%02x%02x\n", line++, c, e, f, back[0], back[1], back[2], back[3]);
    }
    printf("%d htoa_null_array %d\n", line++, (int)cuMemcpyHtoA(nullptr, 0, host, 4));
    printf("%d htoa_null_host %d\n", line++, (int)cuMemcpyHtoA(one, 0, nullptr, 4));
    printf("%d atoh_null_host %d\n", line++, (int)cuMemcpyAtoH(nullptr, one, 0, 4));
    printf("%d atod_null_device %d\n", line++, (int)cuMemcpyAtoD(0, one, 0, 4));
    memset(back, 0, sizeof back);
    const int a1 = (int)cuMemcpyHtoAAsync(one, 8, host, 16, 0);
    const int a2 = (int)cuMemcpyAtoHAsync(back, one, 0, 32, 0);
    const int a3 = (int)cuCtxSynchronize();
    printf("%d async %d %d %d %016llx\n", line++, a1, a2, a3, digest(back, 32));
    cuArrayDestroy(one);
    cuArrayDestroy(other);
    cuArrayDestroy(two);
    cuMemFree(dev);
  }
  // mipmapped arrays
  {
    const size_t shapes[][3] = {{8, 8, 0}, {8, 0, 0}, {8, 8, 8}, {8, 8, 3}};
    const unsigned flags[] = {0, CUDA_ARRAY3D_LAYERED, CUDA_ARRAY3D_SURFACE_LDST, CUDA_ARRAY3D_CUBEMAP, CUDA_ARRAY3D_TEXTURE_GATHER};
    for (unsigned fl : flags)
      for (const auto& s : shapes)
        for (unsigned levels : {0u, 1u, 4u, 9u}) {
          CUDA_ARRAY3D_DESCRIPTOR d;
          memset(&d, 0, sizeof d);
          d.Width = s[0], d.Height = s[1], d.Depth = fl == CUDA_ARRAY3D_CUBEMAP ? 6 : s[2], d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1, d.Flags = fl;
          CUmipmappedArray m = (CUmipmappedArray)0x5a5a;
          const int e = (int)cuMipmappedArrayCreate(&m, &d, levels);
          printf("%d mipmap_%x_%zu_%zu_%zu_l%u %d\n", line++, fl, d.Width, d.Height, d.Depth, levels, e);
          if (e) continue;
          for (unsigned l = 0; l < 6; l++) {
            CUarray a = (CUarray)0x5a5a;
            const int g = (int)cuMipmappedArrayGetLevel(&a, m, l);
            CUDA_ARRAY3D_DESCRIPTOR b;
            memset(&b, 0x5a, sizeof b);
            const int h = g ? -1 : (int)cuArray3DGetDescriptor(&b, a);
            cudaArray_t r = nullptr;
            const int k = (int)cudaGetMipmappedArrayLevel(&r, (cudaMipmappedArray_t)m, l);
            printf("%d mipmap_%x_%zu_%zu_%zu_l%u level%u %d %d %zu %zu %zu flags %u same %d\n", line++, fl, d.Width, d.Height, d.Depth, levels, l, g, h,
                   g ? 0 : b.Width, g ? 0 : b.Height, g ? 0 : b.Depth, g ? 0 : b.Flags, !g && !k && (CUarray)r == a);
            if (l == 1 && !g) printf("%d mipmap_level_destroyed %d\n", line++, (int)LEVEL_DESTROY(a));
          }
          printf("%d mipmap_destroy %d\n", line++, (int)cuMipmappedArrayDestroy(m));
        }
    CUDA_ARRAY3D_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    d.Width = 8, d.Height = 8, d.Format = CU_AD_FORMAT_FLOAT, d.NumChannels = 1;
    CUmipmappedArray m;
    printf("%d mipmap_null_handle %d\n", line++, (int)cuMipmappedArrayCreate(nullptr, &d, 2));
    printf("%d mipmap_null_descriptor %d\n", line++, (int)cuMipmappedArrayCreate(&m, nullptr, 2));
    cuMipmappedArrayCreate(&m, &d, 2);
    CUarray a;
    printf("%d level_null_out %d\n", line++, (int)cuMipmappedArrayGetLevel(nullptr, m, 0));
    printf("%d level_of_null %d\n", line++, (int)cuMipmappedArrayGetLevel(&a, nullptr, 0));
    printf("%d mipmap_destroy_null %d\n", line++, (int)cuMipmappedArrayDestroy(nullptr));
    cudaMipmappedArray_t rm;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
    cudaMallocMipmappedArray(&rm, &c, make_cudaExtent(8, 8, 0), 3, 0);
    printf("%d runtime_mipmap_level_by_driver %d\n", line++, (int)cuMipmappedArrayGetLevel(&a, (CUmipmappedArray)rm, 2));
    printf("%d runtime_mipmap_destroyed_by_driver %d\n", line++, (int)cuMipmappedArrayDestroy((CUmipmappedArray)rm));
    printf("%d driver_mipmap_freed_by_runtime %d\n", line++, (int)cudaFreeMipmappedArray((cudaMipmappedArray_t)m));
  }
  // planes: an array of one plane has none
  {
    CUDA_ARRAY_DESCRIPTOR d;
    memset(&d, 0, sizeof d);
    d.Width = 8, d.Height = 4, d.Format = CU_AD_FORMAT_UNSIGNED_INT8, d.NumChannels = 1;
    CUarray a, p = (CUarray)0x5a5a;
    cuArrayCreate(&a, &d);
    printf("%d plane_0 %d written %d\n", line++, (int)cuArrayGetPlane(&p, a, 0), p != (CUarray)0x5a5a);
    printf("%d plane_1 %d\n", line++, (int)cuArrayGetPlane(&p, a, 1));
    printf("%d plane_null_out %d\n", line++, (int)cuArrayGetPlane(nullptr, a, 0));
    printf("%d plane_of_null %d\n", line++, (int)cuArrayGetPlane(&p, nullptr, 0));
    cuArrayDestroy(a);
  }
  printf("%d end\n", line++);
  return 0;
}

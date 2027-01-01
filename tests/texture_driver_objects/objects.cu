// The driver's texture objects (cuTexObjectCreate, cuTexObjectDestroy, cuTexObjectGetResourceDesc, cuTexObjectGetTextureDesc,
// cuTexObjectGetResourceViewDesc) over arrays, mipmapped arrays, linear and pitched memory of the runtime: what they answer, what the
// runtime reads back from the same handle, reads through them and through a runtime texture of the same memory, and their errors.
// A line has its number, its name and what the calls answer.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#ifdef __CUDACC__
#define LAUNCH(kernel, n) kernel<<<1, n>>>
#endif

static int line = 0;
static unsigned bits(float f) {
  unsigned u;
  memcpy(&u, &f, 4);
  return u;
}

__global__ void fetch2d(unsigned long long t, float* out) {
  const int i = threadIdx.x;
  const float x = (i % 8) * 0.37f - 0.5f, y = (i / 8) * 0.29f - 0.25f;
  out[i] = tex2D<float>((cudaTextureObject_t)t, x, y);
}
__global__ void fetch1d(unsigned long long t, float* out) {
  const int i = threadIdx.x;
  out[i] = tex1Dfetch<float>((cudaTextureObject_t)t, i - 2);
}

static void show_tex(const char* what, CUtexObject t) {
  CUDA_TEXTURE_DESC d;
  memset(&d, 0x5a, sizeof d);
  const int e = (int)cuTexObjectGetTextureDesc(&d, t);
  printf("%d %s texdesc %d am %d %d %d fm %d flags %u aniso %u mfm %d bias %08x min %08x max %08x border %08x %08x %08x %08x\n", line++, what, e,
         (int)d.addressMode[0], (int)d.addressMode[1], (int)d.addressMode[2], (int)d.filterMode, d.flags, d.maxAnisotropy, (int)d.mipmapFilterMode,
         bits(d.mipmapLevelBias), bits(d.minMipmapLevelClamp), bits(d.maxMipmapLevelClamp), bits(d.borderColor[0]), bits(d.borderColor[1]),
         bits(d.borderColor[2]), bits(d.borderColor[3]));
  cudaTextureDesc r;
  memset(&r, 0x5a, sizeof r);
  const int f = (int)cudaGetTextureObjectTextureDesc(&r, (cudaTextureObject_t)t);
  printf("%d %s runtime_texdesc %d am %d %d %d fm %d read %d srgb %d norm %d aniso %u seamless %d trilinear_off %d\n", line++, what, f,
         (int)r.addressMode[0], (int)r.addressMode[1], (int)r.addressMode[2], (int)r.filterMode, (int)r.readMode, r.sRGB, r.normalizedCoords,
         r.maxAnisotropy, r.seamlessCubemap, r.disableTrilinearOptimization);
}
static void show_res(const char* what, CUtexObject t) {
  CUDA_RESOURCE_DESC d;
  memset(&d, 0x5a, sizeof d);
  const int e = (int)cuTexObjectGetResourceDesc(&d, t);
  printf("%d %s resdesc %d type %d", line++, what, e, (int)d.resType);
  if (d.resType == CU_RESOURCE_TYPE_LINEAR) printf(" format %d channels %u size %zu", (int)d.res.linear.format, d.res.linear.numChannels, d.res.linear.sizeInBytes);
  if (d.resType == CU_RESOURCE_TYPE_PITCH2D)
    printf(" format %d channels %u w %zu h %zu pitch %zu", (int)d.res.pitch2D.format, d.res.pitch2D.numChannels, d.res.pitch2D.width, d.res.pitch2D.height, d.res.pitch2D.pitchInBytes);
  printf(" flags %u\n", d.flags);
  CUDA_RESOURCE_VIEW_DESC v;
  memset(&v, 0x5a, sizeof v);
  const int f = (int)cuTexObjectGetResourceViewDesc(&v, t);
  printf("%d %s viewdesc %d format %d w %zu h %zu d %zu levels %u %u layers %u %u\n", line++, what, f, (int)v.format, v.width, v.height, v.depth,
         v.firstMipmapLevel, v.lastMipmapLevel, v.firstLayer, v.lastLayer);
  cudaResourceDesc r;
  memset(&r, 0x5a, sizeof r);
  const int g = (int)cudaGetTextureObjectResourceDesc(&r, (cudaTextureObject_t)t);
  printf("%d %s runtime_resdesc %d type %d", line++, what, g, (int)r.resType);
  if (r.resType == cudaResourceTypeLinear) printf(" desc %d,%d,%d,%d,%d size %zu", r.res.linear.desc.x, r.res.linear.desc.y, r.res.linear.desc.z, r.res.linear.desc.w, (int)r.res.linear.desc.f, r.res.linear.sizeInBytes);
  if (r.resType == cudaResourceTypePitch2D)
    printf(" desc %d,%d,%d,%d,%d w %zu h %zu pitch %zu", r.res.pitch2D.desc.x, r.res.pitch2D.desc.y, r.res.pitch2D.desc.z, r.res.pitch2D.desc.w, (int)r.res.pitch2D.desc.f,
           r.res.pitch2D.width, r.res.pitch2D.height, r.res.pitch2D.pitchInBytes);
  printf("\n");
}
static unsigned long long digest(const float* v, int n) {
  unsigned long long h = 0xcbf29ce484222325ull;
  for (int i = 0; i < n; i++)
    for (int b = 0; b < 4; b++) h = (h ^ ((bits(v[i]) >> (8 * b)) & 255)) * 0x100000001b3ull;
  return h;
}

int main() {
  cuInit(0);
  cudaFree(0);
  const int W = 6, H = 5;
  float host[W * H];
  for (int i = 0; i < W * H; i++) host[i] = i * 1.25f - 7.0f;
  const cudaChannelFormatDesc fd = cudaCreateChannelDesc<float>();
  cudaArray_t arr;
  cudaMallocArray(&arr, &fd, W, H);
  cudaMemcpy3DParms copy;
  memset(&copy, 0, sizeof copy);
  copy.srcPtr = make_cudaPitchedPtr(host, W * 4, W, H), copy.dstArray = arr, copy.extent = make_cudaExtent(W, H, 1), copy.kind = cudaMemcpyHostToDevice;
  cudaMemcpy3D(&copy);
  cudaMipmappedArray_t mip;
  cudaMallocMipmappedArray(&mip, &fd, make_cudaExtent(8, 8, 0), 4, 0);
  float* dev;
  cudaMalloc(&dev, 256 * 4);
  cudaMemcpy(dev, host, W * H * 4, cudaMemcpyHostToDevice);
  float* out;
  cudaMalloc(&out, 64 * 4);
  float got[64];

  // over an array, with each set of flags and modes
  const unsigned flags[] = {0, CU_TRSF_READ_AS_INTEGER, CU_TRSF_NORMALIZED_COORDINATES, CU_TRSF_READ_AS_INTEGER | CU_TRSF_NORMALIZED_COORDINATES, CU_TRSF_SRGB,
                            CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION, CU_TRSF_SEAMLESS_CUBEMAP, 0x04, 0x08, 0x80, 0x100, 0xffffffffu};
  for (unsigned f : flags) {
    CUDA_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = CU_RESOURCE_TYPE_ARRAY;
    rd.res.array.hArray = (CUarray)arr;
    CUDA_TEXTURE_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP, td.addressMode[1] = CU_TR_ADDRESS_MODE_BORDER, td.addressMode[2] = CU_TR_ADDRESS_MODE_MIRROR;
    td.filterMode = CU_TR_FILTER_MODE_LINEAR, td.flags = f, td.maxAnisotropy = 4, td.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
    td.mipmapLevelBias = 0.5f, td.minMipmapLevelClamp = 0.25f, td.maxMipmapLevelClamp = 3.0f, td.borderColor[0] = 1.5f, td.borderColor[3] = -2.0f;
    CUtexObject t = 0x5a5a;
    const int e = (int)cuTexObjectCreate(&t, &rd, &td, nullptr);
    printf("%d array_flags_%x create %d written %d\n", line++, f, e, t != 0x5a5a);
    if (e) continue;
    char name[32];
    snprintf(name, sizeof name, "array_flags_%x", f);
    show_tex(name, t);
    show_res(name, t);
    cuTexObjectDestroy(t);
  }
  // reads through a driver object and a runtime one over the same array
  {
    CUDA_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = CU_RESOURCE_TYPE_ARRAY;
    rd.res.array.hArray = (CUarray)arr;
    CUDA_TEXTURE_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    td.filterMode = CU_TR_FILTER_MODE_LINEAR, td.flags = CU_TRSF_NORMALIZED_COORDINATES;
    CUtexObject t;
    const int e = (int)cuTexObjectCreate(&t, &rd, &td, nullptr);
    LAUNCH(fetch2d, 64)(t, out);
    const int s = (int)cudaDeviceSynchronize();
    cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
    printf("%d fetch_driver %d %d digest %016llx %08x %08x %08x\n", line++, e, s, digest(got, 64), bits(got[0]), bits(got[9]), bits(got[63]));
    cudaResourceDesc rr;
    memset(&rr, 0, sizeof rr);
    rr.resType = cudaResourceTypeArray, rr.res.array.array = arr;
    cudaTextureDesc tt;
    memset(&tt, 0, sizeof tt);
    tt.addressMode[0] = tt.addressMode[1] = cudaAddressModeClamp, tt.filterMode = cudaFilterModeLinear, tt.normalizedCoords = 1;
    cudaTextureObject_t r;
    const int g = (int)cudaCreateTextureObject(&r, &rr, &tt, nullptr);
    LAUNCH(fetch2d, 64)(r, out);
    const int s2 = (int)cudaDeviceSynchronize();
    cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
    printf("%d fetch_runtime %d %d digest %016llx %08x %08x %08x\n", line++, g, s2, digest(got, 64), bits(got[0]), bits(got[9]), bits(got[63]));
    printf("%d destroy_runtime_by_driver %d\n", line++, (int)cuTexObjectDestroy(r));
    printf("%d destroy_driver_by_runtime %d\n", line++, (int)cudaDestroyTextureObject(t));
    printf("%d destroy_again %d\n", line++, (int)cuTexObjectDestroy(t));
    show_tex("destroyed", t);
    show_res("destroyed", t);
  }
  // over a mipmapped array, with and without a view
  for (int view = 0; view < 2; view++) {
    CUDA_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    rd.res.mipmap.hMipmappedArray = (CUmipmappedArray)mip;
    CUDA_TEXTURE_DESC td;
    memset(&td, 0, sizeof td);
    td.flags = CU_TRSF_NORMALIZED_COORDINATES, td.maxMipmapLevelClamp = 3.0f;
    CUDA_RESOURCE_VIEW_DESC vd;
    memset(&vd, 0, sizeof vd);
    vd.format = CU_RES_VIEW_FORMAT_FLOAT_1X32, vd.width = 4, vd.height = 4, vd.firstMipmapLevel = 1, vd.lastMipmapLevel = 3;
    CUtexObject t = 0x5a5a;
    const int e = (int)cuTexObjectCreate(&t, &rd, &td, view ? &vd : nullptr);
    printf("%d mipmap_view%d create %d\n", line++, view, e);
    if (e) continue;
    show_tex(view ? "mipmap_view" : "mipmap", t);
    show_res(view ? "mipmap_view" : "mipmap", t);
    cuTexObjectDestroy(t);
  }
  // over linear memory, with formats and channels
  const int formats[] = {CU_AD_FORMAT_UNSIGNED_INT8, CU_AD_FORMAT_UNSIGNED_INT16, CU_AD_FORMAT_UNSIGNED_INT32, CU_AD_FORMAT_SIGNED_INT8,
                         CU_AD_FORMAT_SIGNED_INT16, CU_AD_FORMAT_SIGNED_INT32, CU_AD_FORMAT_HALF, CU_AD_FORMAT_FLOAT, 0, 0x7f};
  for (int fmt : formats)
    for (unsigned ch : {1u, 2u, 3u, 4u}) {
      CUDA_RESOURCE_DESC rd;
      memset(&rd, 0, sizeof rd);
      rd.resType = CU_RESOURCE_TYPE_LINEAR;
      rd.res.linear.devPtr = (CUdeviceptr)dev, rd.res.linear.format = (CUarray_format)fmt, rd.res.linear.numChannels = ch, rd.res.linear.sizeInBytes = 256;
      CUDA_TEXTURE_DESC td;
      memset(&td, 0, sizeof td);
      CUtexObject t = 0x5a5a;
      const int e = (int)cuTexObjectCreate(&t, &rd, &td, nullptr);
      printf("%d linear_format_%x_%u create %d\n", line++, fmt, ch, e);
      if (e) continue;
      if (fmt == CU_AD_FORMAT_FLOAT && ch == 1) {
        char name[32];
        snprintf(name, sizeof name, "linear_format_%x_%u", fmt, ch);
        show_tex(name, t);
        show_res(name, t);
        LAUNCH(fetch1d, 64)(t, out);
        const int s = (int)cudaDeviceSynchronize();
        cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
        printf("%d fetch_linear %d digest %016llx %08x %08x %08x\n", line++, s, digest(got, 64), bits(got[0]), bits(got[2]), bits(got[40]));
      }
      cuTexObjectDestroy(t);
    }
  // over pitched memory
  for (size_t pitch : {(size_t)32, (size_t)64, (size_t)24}) {
    CUDA_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = CU_RESOURCE_TYPE_PITCH2D;
    rd.res.pitch2D.devPtr = (CUdeviceptr)dev, rd.res.pitch2D.format = CU_AD_FORMAT_FLOAT, rd.res.pitch2D.numChannels = 1;
    rd.res.pitch2D.width = 6, rd.res.pitch2D.height = 4, rd.res.pitch2D.pitchInBytes = pitch;
    CUDA_TEXTURE_DESC td;
    memset(&td, 0, sizeof td);
    CUtexObject t = 0x5a5a;
    const int e = (int)cuTexObjectCreate(&t, &rd, &td, nullptr);
    printf("%d pitch2d_%zu create %d\n", line++, pitch, e);
    if (e) continue;
    char name[32];
    snprintf(name, sizeof name, "pitch2d_%zu", pitch);
    show_res(name, t);
    cuTexObjectDestroy(t);
  }
  // errors
  {
    CUDA_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = CU_RESOURCE_TYPE_ARRAY;
    rd.res.array.hArray = (CUarray)arr;
    CUDA_TEXTURE_DESC td;
    memset(&td, 0, sizeof td);
    CUtexObject t = 0x5a5a;
    printf("%d null_object %d\n", line++, (int)cuTexObjectCreate(nullptr, &rd, &td, nullptr));
    printf("%d null_resource %d written %d\n", line++, (int)cuTexObjectCreate(&t, nullptr, &td, nullptr), t != 0x5a5a);
    printf("%d null_texture %d written %d\n", line++, (int)cuTexObjectCreate(&t, &rd, nullptr, nullptr), t != 0x5a5a);
    CUDA_RESOURCE_DESC bad = rd;
    bad.flags = 1;
    printf("%d resource_flags %d\n", line++, (int)cuTexObjectCreate(&t, &bad, &td, nullptr));
    bad = rd;
    bad.resType = (CUresourcetype)4;
    printf("%d resource_type_4 %d\n", line++, (int)cuTexObjectCreate(&t, &bad, &td, nullptr));
    bad.resType = CU_RESOURCE_TYPE_ARRAY, bad.res.array.hArray = nullptr;
    printf("%d null_array %d\n", line++, (int)cuTexObjectCreate(&t, &bad, &td, nullptr));
    CUDA_TEXTURE_DESC tb = td;
    tb.addressMode[0] = (CUaddress_mode)4;
    printf("%d address_mode_4 %d\n", line++, (int)cuTexObjectCreate(&t, &rd, &tb, nullptr));
    tb = td;
    tb.filterMode = (CUfilter_mode)2;
    printf("%d filter_mode_2 %d\n", line++, (int)cuTexObjectCreate(&t, &rd, &tb, nullptr));
    tb = td;
    tb.mipmapFilterMode = (CUfilter_mode)2;
    printf("%d mipmap_filter_mode_2 %d\n", line++, (int)cuTexObjectCreate(&t, &rd, &tb, nullptr));
    CUDA_RESOURCE_DESC lin;
    memset(&lin, 0, sizeof lin);
    lin.resType = CU_RESOURCE_TYPE_LINEAR;
    lin.res.linear.devPtr = (CUdeviceptr)dev, lin.res.linear.format = CU_AD_FORMAT_FLOAT, lin.res.linear.numChannels = 1, lin.res.linear.sizeInBytes = 0;
    printf("%d linear_size_0 %d\n", line++, (int)cuTexObjectCreate(&t, &lin, &td, nullptr));
    lin.res.linear.sizeInBytes = 256, lin.res.linear.devPtr = 0;
    printf("%d linear_null %d\n", line++, (int)cuTexObjectCreate(&t, &lin, &td, nullptr));
    printf("%d destroy_0 %d\n", line++, (int)cuTexObjectDestroy(0));
    printf("%d destroy_never_made %d\n", line++, (int)cuTexObjectDestroy(0x123456789ull));
    CUtexObject ok;
    cuTexObjectCreate(&ok, &rd, &td, nullptr);
    printf("%d get_texture_null %d\n", line++, (int)cuTexObjectGetTextureDesc(nullptr, ok));
    printf("%d get_resource_null %d\n", line++, (int)cuTexObjectGetResourceDesc(nullptr, ok));
    printf("%d get_view_null %d\n", line++, (int)cuTexObjectGetResourceViewDesc(nullptr, ok));
    CUDA_TEXTURE_DESC back;
    printf("%d get_texture_0 %d\n", line++, (int)cuTexObjectGetTextureDesc(&back, 0));
    cuTexObjectDestroy(ok);
  }
  printf("%d end\n", line++);
  return 0;
}

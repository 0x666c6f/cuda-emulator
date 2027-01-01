// tex1Dfetch into each of the 29 types that CUDA declares for it, on linear memory of 36 formats: whole numbers of 8, 16 and 32 bits, signed and unsigned, FP16 and FP32, those of 8 and 16
// bits also read as normalized floats, each with one, two and four channels. 64 texels, the first ones NaN with a payload, signed zeros, subnormals, infinities and the ends of whole numbers, and
// 6 places outside: -1, the width, one more, INT_MIN, INT_MAX and 2^27. A line for each format: its number, its name, the digest of the bytes of all 29 types for the 70 places, and for four ways
// to make each type from the four words of uint4 reads at the same places the digest of the bytes they give: the low bits, the nearest number the type has, the high bits, the next word.
// Last the digest of the uint4 reads.   fetch_types [LINE]: the bytes of that line too.
#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <limits>
#include <vector>

#ifndef FETCH_AT
#define FETCH_AT(x, width) (x) // replay.cpp puts a wrong place here
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

// The type, its element and how many it has. Plain char is made as unsigned char, as on the AArch64 host of the GB10, so that the ways are the same on x86-64.
#define TYPES(X)                                                                                                                                                            \
  X(char, unsigned char, 1) X(signed char, signed char, 1) X(char1, signed char, 1) X(char2, signed char, 2) X(char4, signed char, 4) X(unsigned char, unsigned char, 1)           \
  X(uchar1, unsigned char, 1) X(uchar2, unsigned char, 2) X(uchar4, unsigned char, 4) X(short, short, 1) X(short1, short, 1) X(short2, short, 2) X(short4, short, 4)       \
  X(unsigned short, unsigned short, 1) X(ushort1, unsigned short, 1) X(ushort2, unsigned short, 2) X(ushort4, unsigned short, 4) X(int, int, 1) X(int1, int, 1)            \
  X(int2, int, 2) X(int4, int, 4) X(unsigned int, unsigned int, 1) X(uint1, unsigned int, 1) X(uint2, unsigned int, 2) X(uint4, unsigned int, 4) X(float, float, 1)       \
  X(float1, float, 1) X(float2, float, 2) X(float4, float, 4)
#define SIZE_OF(T, E, N) +(int)sizeof(T)
constexpr int kTypeBytes = 0 TYPES(SIZE_OF);
#undef SIZE_OF
constexpr int kTexels = 64, kOutside = 6, kPlaces = kTexels + kOutside, kFormats = 12, kLines = 3 * kFormats;

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned long long digest(const void* bytes, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull; // FNV-1a
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)bytes)[i]) * 0x100000001b3ull;
  return h;
}

template <class T>
__device__ int put(unsigned char* to, int at, T v) {
  memcpy(to + at, &v, sizeof v);
  return at + (int)sizeof v;
}
__global__ void read_types(cudaTextureObject_t t, const int* places, unsigned char* out, int width, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int x = FETCH_AT(places[i], width);
  unsigned char* const to = out + (size_t)i * kTypeBytes;
  int at = 0;
#define ONE(T, E, N) at = put(to, at, tex1Dfetch<T>(t, x));
  TYPES(ONE)
#undef ONE
}
__global__ void read_words(cudaTextureObject_t t, const int* places, uint4* out, int width, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = tex1Dfetch<uint4>(t, FETCH_AT(places[i], width));
}

enum Way { LOW, NEAREST, HIGH, NEXT, WAYS };
template <class E, int N>
static int made(unsigned char* to, int at, const unsigned* words, Way way) {
  for (int i = 0; i < N; i++) {
    unsigned w = words[way == NEXT ? (i + 1) % 4 : i];
    if (sizeof(E) < 4 && way == HIGH) w >>= 32 - 8 * sizeof(E);
    if (sizeof(E) < 4 && way == NEAREST)
      w = std::numeric_limits<E>::is_signed ? (unsigned)std::min(std::max((int)w, (int)std::numeric_limits<E>::min()), (int)std::numeric_limits<E>::max())
                                            : std::min(w, (unsigned)std::numeric_limits<E>::max());
    memcpy(to + at, &w, sizeof(E)); // the low bytes: little-endian
    at += (int)sizeof(E);
  }
  return at;
}

struct Format {
  const char* name;
  cudaChannelFormatKind kind;
  int bits;
  cudaTextureReadMode mode;
};
static const Format kAll[kFormats] = {
    {"u8", cudaChannelFormatKindUnsigned, 8, cudaReadModeElementType},      {"s8", cudaChannelFormatKindSigned, 8, cudaReadModeElementType},
    {"u16", cudaChannelFormatKindUnsigned, 16, cudaReadModeElementType},    {"s16", cudaChannelFormatKindSigned, 16, cudaReadModeElementType},
    {"u32", cudaChannelFormatKindUnsigned, 32, cudaReadModeElementType},    {"s32", cudaChannelFormatKindSigned, 32, cudaReadModeElementType},
    {"f16", cudaChannelFormatKindFloat, 16, cudaReadModeElementType},       {"f32", cudaChannelFormatKindFloat, 32, cudaReadModeElementType},
    {"unorm8", cudaChannelFormatKindUnsigned, 8, cudaReadModeNormalizedFloat}, {"snorm8", cudaChannelFormatKindSigned, 8, cudaReadModeNormalizedFloat},
    {"unorm16", cudaChannelFormatKindUnsigned, 16, cudaReadModeNormalizedFloat}, {"snorm16", cudaChannelFormatKindSigned, 16, cudaReadModeNormalizedFloat},
};
static const unsigned kSpecial8[] = {0x00, 0x7f, 0x80, 0xff, 0x01, 0xfe, 0x81, 0x40};
static const unsigned kSpecial16[] = {0x0000, 0x7fff, 0x8000, 0xffff, 0x7e01, 0xfc00, 0x8001, 0x0001, 0x7c00, 0x3c00, 0xfdff, 0x03ff};
static const unsigned kSpecial32[] = {0x00000000u, 0x7fffffffu, 0x80000000u, 0xffffffffu, 0x7fc00001u, 0xff800000u, 0x00000001u, 0x7f800000u,
                                      0x80000001u, 0x3f800000u, 0xffbfffffu, 0x007fffffu, 0x7f7fffffu, 0x00800000u};

int capture(int only) {
  int places[kPlaces];
  for (int i = 0; i < kTexels; i++) places[i] = i;
  const int outside[kOutside] = {-1, kTexels, kTexels + 1, INT_MIN, INT_MAX, 1 << 27};
  memcpy(places + kTexels, outside, sizeof outside);
  int* at = nullptr;
  unsigned char* types = nullptr;
  uint4* words = nullptr;
  ok(cudaMalloc((void**)&at, sizeof places), "cudaMalloc");
  ok(cudaMalloc((void**)&types, (size_t)kPlaces * kTypeBytes), "cudaMalloc");
  ok(cudaMalloc((void**)&words, kPlaces * sizeof(uint4)), "cudaMalloc");
  ok(cudaMemcpy(at, places, sizeof places, cudaMemcpyHostToDevice), "cudaMemcpy");
  unsigned state = 1297u;
  for (int line = 0; line < kLines; line++) {
    const Format& f = kAll[line % kFormats];
    const int channels = line < kFormats ? 1 : line < 2 * kFormats ? 2 : 4, size = f.bits / 8, elements = kTexels * channels;
    std::vector<unsigned char> texels((size_t)elements * size);
    const unsigned* const special = size == 1 ? kSpecial8 : size == 2 ? kSpecial16 : kSpecial32;
    const int specials = size == 1 ? 8 : size == 2 ? 12 : 14;
    for (int e = 0; e < elements; e++) {
      state = state * 1664525u + 1013904223u;
      const unsigned v = e < specials ? special[e] : state;
      memcpy(&texels[(size_t)e * size], &v, size);
    }
    void* memory = nullptr;
    ok(cudaMalloc(&memory, texels.size()), "cudaMalloc");
    ok(cudaMemcpy(memory, texels.data(), texels.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = memory, r.res.linear.sizeInBytes = texels.size();
    r.res.linear.desc = cudaCreateChannelDesc(f.bits, channels > 1 ? f.bits : 0, channels > 2 ? f.bits : 0, channels > 2 ? f.bits : 0, f.kind);
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    t.readMode = f.mode;
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
    LAUNCH(read_types, kPlaces)(object, at, types, kTexels, kPlaces);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    LAUNCH(read_words, kPlaces)(object, at, words, kTexels, kPlaces);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<unsigned char> got((size_t)kPlaces * kTypeBytes);
    std::vector<uint4> four(kPlaces);
    ok(cudaMemcpy(got.data(), types, got.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
    ok(cudaMemcpy(four.data(), words, four.size() * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
    printf("%d %s/%d %016llx", line, f.name, channels, digest(got.data(), got.size()));
    for (int way = 0; way < WAYS; way++) {
      std::vector<unsigned char> other(got.size());
      for (int i = 0; i < kPlaces; i++) {
        const unsigned w[4] = {four[i].x, four[i].y, four[i].z, four[i].w};
        int k = 0;
#define ONE(T, E, N) k = made<E, N>(&other[(size_t)i * kTypeBytes], k, w, (Way)way);
        TYPES(ONE)
#undef ONE
      }
      printf(" %016llx", digest(other.data(), other.size()));
    }
    printf(" %016llx\n", digest(four.data(), four.size() * sizeof(uint4)));
    if (line == only)
      for (int i = 0; i < kPlaces; i++) {
        printf("%d", places[i]);
        for (int b = 0; b < kTypeBytes; b++) printf(" %02x", got[(size_t)i * kTypeBytes + b]);
        printf("\n");
      }
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    ok(cudaFree(memory), "cudaFree");
  }
  ok(cudaFree(at), "cudaFree");
  ok(cudaFree(types), "cudaFree");
  ok(cudaFree(words), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return capture(argc > 1 ? atoi(argv[1]) : -1); }
#endif

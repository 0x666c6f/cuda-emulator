// Every read of a texture object, by number. nvcc and the emulator compile this file as it is.
#pragma once
struct Query {
  float x, y, z;
  int layer; // the texel of tex1Dfetch, the component of tex2Dgather too
  float level;
  float dx[3], dy[3];
};
enum Op { FETCH1D, T1D, T2D, T3D, T1DL, T2DL, GATHER, L1D, L2D, L3D, L1DL, L2DL, G1D, G2D, G1DL, G2DL,
          CUBE, CUBEL, LCUBE, LCUBEL, G3D, GCUBE, GCUBEL, OPS };

template <class T>
__device__ T fetch(int op, cudaTextureObject_t t, const Query& q) {
  const float x = q.x, y = q.y, z = q.z, l = q.level;
  const int n = q.layer;
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 dx4 = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy4 = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  switch (op) {
    case FETCH1D: return tex1Dfetch<T>(t, n);
    case T1D: return tex1D<T>(t, x);
    case T2D: return tex2D<T>(t, x, y);
    case T3D: return tex3D<T>(t, x, y, z);
    case T1DL: return tex1DLayered<T>(t, x, n);
    case T2DL: return tex2DLayered<T>(t, x, y, n);
    case GATHER:
      switch (n & 3) { // the component is a constant of the instruction
        case 0: return tex2Dgather<T>(t, x, y);
        case 1: return tex2Dgather<T>(t, x, y, 1);
        case 2: return tex2Dgather<T>(t, x, y, 2);
        default: return tex2Dgather<T>(t, x, y, 3);
      }
    case L1D: return tex1DLod<T>(t, x, l);
    case L2D: return tex2DLod<T>(t, x, y, l);
    case L3D: return tex3DLod<T>(t, x, y, z, l);
    case L1DL: return tex1DLayeredLod<T>(t, x, n, l);
    case L2DL: return tex2DLayeredLod<T>(t, x, y, n, l);
    case G1D: return tex1DGrad<T>(t, x, dx.x, dy.x);
    case G2D: return tex2DGrad<T>(t, x, y, dx, dy);
    case G1DL: return tex1DLayeredGrad<T>(t, x, n, dx.x, dy.x);
    case G2DL: return tex2DLayeredGrad<T>(t, x, y, n, dx, dy);
    case CUBE: return texCubemap<T>(t, x, y, z);
    case CUBEL: return texCubemapLayered<T>(t, x, y, z, n);
    case LCUBE: return texCubemapLod<T>(t, x, y, z, l);
    case LCUBEL: return texCubemapLayeredLod<T>(t, x, y, z, n, l);
    case G3D: return tex3DGrad<T>(t, x, y, z, dx4, dy4);
    case GCUBE: return texCubemapGrad<T>(t, x, y, z, dx4, dy4);
    default: return texCubemapLayeredGrad<T>(t, x, y, z, n, dx4, dy4);
  }
}
// The forms that also tell whether the memory behind the texels is there. It is, for every array that is not sparse.
template <class T>
__device__ T fetch_sparse(int op, cudaTextureObject_t t, const Query& q, bool* there) {
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 dx4 = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy4 = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  switch (op) {
    case T2D: return tex2D<T>(t, q.x, q.y, there);
    case T3D: return tex3D<T>(t, q.x, q.y, q.z, there);
    case T2DL: return tex2DLayered<T>(t, q.x, q.y, q.layer, there);
    case L2D: return tex2DLod<T>(t, q.x, q.y, q.level, there);
    case L3D: return tex3DLod<T>(t, q.x, q.y, q.z, q.level, there);
    case L2DL: return tex2DLayeredLod<T>(t, q.x, q.y, q.layer, q.level, there);
    case G2D: return tex2DGrad<T>(t, q.x, q.y, dx, dy, there);
    case G2DL: return tex2DLayeredGrad<T>(t, q.x, q.y, q.layer, dx, dy, there);
    case G3D: return tex3DGrad<T>(t, q.x, q.y, q.z, dx4, dy4, there);
    default:
      switch (q.layer & 3) {
        case 0: return tex2Dgather<T>(t, q.x, q.y, there);
        case 1: return tex2Dgather<T>(t, q.x, q.y, there, 1);
        case 2: return tex2Dgather<T>(t, q.x, q.y, there, 2);
        default: return tex2Dgather<T>(t, q.x, q.y, there, 3);
      }
  }
}
constexpr bool has_sparse(int op) { return op == T2D || op == T3D || op == T2DL || op == GATHER || op == L2D || op == L3D || op == L2DL || op == G2D || op == G2DL || op == G3D; }

template <class T>
__global__ void read_all(cudaTextureObject_t t, const Query* q, unsigned* out, int op, int sparse, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool there = true;
  const T v = sparse ? fetch_sparse<T>(op, t, q[i], &there) : fetch<T>(op, t, q[i]);
  *(T*)(out + 4 * (size_t)i) = v;
  if (!there) out[4 * (size_t)i] ^= 0x5A5A5A5Au;
}
// The same read into each type that a read can give: the bytes one behind the other.
template <class T>
__device__ int put(unsigned char* to, int at, const T& v) {
  const unsigned char* from = (const unsigned char*)&v;
  for (int i = 0; i < (int)sizeof(T); i++) to[at + i] = from[i];
  return at + (int)sizeof(T);
}
#define TYPES4(X, V) X(V##1) X(V##2) X(V##4)
#define TYPES(X)                                                                                                             \
  X(char) X(signed char) TYPES4(X, char) X(unsigned char) TYPES4(X, uchar) X(short) TYPES4(X, short) X(unsigned short)       \
  TYPES4(X, ushort) X(int) TYPES4(X, int) X(unsigned int) TYPES4(X, uint) X(float) TYPES4(X, float)
#define SIZE(T) +(int)sizeof(T)
constexpr int kTypeBytes = 0 TYPES(SIZE); // 1 more char: `char` and `signed char`
__global__ void read_types(cudaTextureObject_t t, const Query* q, unsigned char* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned char* to = out + (size_t)i * kTypeBytes;
  int at = 0;
#define ONE(T) at = put(to, at, tex2D<T>(t, q[i].x, q[i].y));
  TYPES(ONE)
#undef ONE
}

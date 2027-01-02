/* texture_driver_arrays.cpp — the arrays of the driver. A driver array is a runtime one (cudaMallocArray, cudaMalloc3DArray,
 * cudaMallocMipmappedArray), so each path reads and frees the arrays of the other. What a GB10 answers (tests/texture_driver_arrays):
 * - formats of 8, 16 and 32 bits, signed or not, halves and floats, with 1, 2 or 4 channels; 3 channels, 0, 5 and 8 channels and other formats
 *   are refused; a width of 0 too, a 1D array wider than 131072 and a 2D one higher than 65536;
 * - the flags of cuArray3DCreate are those of the runtime (layered, surface load and store, cubemap, texture gather), also
 *   CUDA_ARRAY3D_VIDEO_ENCODE_DECODE, which it keeps; depth texture, color attachment and other bits are refused;
 * - the copies of bytes take the first row of an array: an offset and a count past it are refused, a count of 0 is not;
 * - cuArrayDestroy of a level of a mipmapped array returns 0 and leaves it; a null array or mipmapped array is CUDA_ERROR_INVALID_HANDLE (400),
 *   a freed one CUDA_ERROR_CONTEXT_IS_DESTROYED (709); an array of one plane has no plane.
 * Fails closed: sparse and deferred-mapping arrays (which a GB10 makes) and the normalized, packed and compressed formats of the driver, with a
 * message. */
#include <stdio.h>
#include <string.h>

#include "cuda.h"
#include "cuda_texture_objects.h"
#include "texture_types.h"

namespace emu {
bool array_live(const cudaArray* a);
bool array_is_level(const cudaArray* a);
unsigned char* array_row(cudaArray* a, size_t* row_bytes);
void array_add_flags(cudaArray* a, unsigned flags);
} // namespace emu

namespace {

CUresult refused(const char* what) {
  fprintf(stderr, "cuda_emu: %s is not supported (EMU-TEXTURE-DRIVER-ARRAYS-01)\n", what);
  return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult from(cudaError_t e) {
  if (e == cudaSuccess) return CUDA_SUCCESS;
  if (e == cudaErrorMemoryAllocation) return CUDA_ERROR_OUT_OF_MEMORY;
  return CUDA_ERROR_INVALID_VALUE;
}
// the runtime's channels of a driver format: 0 done, 1 refused, 2 not supported here
int channels_of(CUarray_format format, unsigned channels, cudaChannelFormatDesc* d) {
  int bits = 0;
  cudaChannelFormatKind kind = cudaChannelFormatKindUnsigned;
  switch (format) {
  case CU_AD_FORMAT_UNSIGNED_INT8: bits = 8; break;
  case CU_AD_FORMAT_UNSIGNED_INT16: bits = 16; break;
  case CU_AD_FORMAT_UNSIGNED_INT32: bits = 32; break;
  case CU_AD_FORMAT_SIGNED_INT8: bits = 8, kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_SIGNED_INT16: bits = 16, kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_SIGNED_INT32: bits = 32, kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_HALF: bits = 16, kind = cudaChannelFormatKindFloat; break;
  case CU_AD_FORMAT_FLOAT: bits = 32, kind = cudaChannelFormatKindFloat; break;
  default: return unsigned(format) >= CU_AD_FORMAT_UNORM_INT8X1 && unsigned(format) <= CU_AD_FORMAT_SNORM_INT16X4 ? 2 : 1; // a GB10 refuses 0xcc to 0xff and other codes with 1
  }
  if (channels != 1 && channels != 2 && channels != 4) return 1;
  *d = cudaCreateChannelDesc(bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 2 ? bits : 0, kind);
  return 0;
}
CUarray_format format_of(const cudaChannelFormatDesc& d) {
  const bool sign = d.f == cudaChannelFormatKindSigned;
  if (d.f == cudaChannelFormatKindFloat) return d.x == 16 ? CU_AD_FORMAT_HALF : CU_AD_FORMAT_FLOAT;
  if (d.x == 8) return sign ? CU_AD_FORMAT_SIGNED_INT8 : CU_AD_FORMAT_UNSIGNED_INT8;
  if (d.x == 16) return sign ? CU_AD_FORMAT_SIGNED_INT16 : CU_AD_FORMAT_UNSIGNED_INT16;
  return sign ? CU_AD_FORMAT_SIGNED_INT32 : CU_AD_FORMAT_UNSIGNED_INT32;
}
unsigned channel_count(const cudaChannelFormatDesc& d) { return (d.x > 0) + (d.y > 0) + (d.z > 0) + (d.w > 0); }
CUresult info(CUarray a, cudaChannelFormatDesc* d, cudaExtent* e, unsigned* flags) {
  if (!a) return CUDA_ERROR_INVALID_HANDLE;
  if (!emu::array_live((const cudaArray*)a)) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  cudaArrayGetInfo(d, e, flags, (cudaArray_t)a);
  return CUDA_SUCCESS;
}
// the bytes of the first row of an array, from an offset, or null
unsigned char* bytes_at(CUarray a, size_t offset, size_t count, CUresult* e) {
  *e = CUDA_SUCCESS;
  if (!a || !emu::array_live((const cudaArray*)a)) {
    *e = CUDA_ERROR_INVALID_VALUE;
    return nullptr;
  }
  size_t row = 0;
  unsigned char* at = emu::array_row((cudaArray*)a, &row);
  if (offset > row || count > row - offset) {
    *e = CUDA_ERROR_INVALID_VALUE;
    return nullptr;
  }
  return at + offset;
}
CUresult make3d(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* d, unsigned levels, CUmipmappedArray* mipmap) {
  if ((!pHandle && !mipmap) || !d) return CUDA_ERROR_INVALID_VALUE;
  const unsigned kept = CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_SURFACE_LDST | CUDA_ARRAY3D_CUBEMAP | CUDA_ARRAY3D_TEXTURE_GATHER;
  if (d->Flags & (CUDA_ARRAY3D_SPARSE | CUDA_ARRAY3D_DEFERRED_MAPPING)) return refused("a sparse or deferred-mapping array of the driver");
  if (d->Flags & ~(kept | CUDA_ARRAY3D_VIDEO_ENCODE_DECODE)) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc c;
  if (const int r = channels_of(d->Format, d->NumChannels, &c)) return r == 2 ? refused("this format of the driver") : CUDA_ERROR_INVALID_VALUE;
  const cudaExtent e = make_cudaExtent(d->Width, d->Height, d->Depth);
  if (mipmap) {
    cudaMipmappedArray_t m;
    if (const cudaError_t r = cudaMallocMipmappedArray(&m, &c, e, levels, d->Flags & kept)) return from(r);
    for (unsigned l = 0;; l++) {
      cudaArray_t level;
      if (cudaGetMipmappedArrayLevel(&level, m, l) != cudaSuccess) break;
      emu::array_add_flags(level, d->Flags & CUDA_ARRAY3D_VIDEO_ENCODE_DECODE);
    }
    *mipmap = (CUmipmappedArray)m;
    return CUDA_SUCCESS;
  }
  cudaArray_t a;
  if (const cudaError_t r = cudaMalloc3DArray(&a, &c, e, d->Flags & kept)) return from(r);
  emu::array_add_flags(a, d->Flags & CUDA_ARRAY3D_VIDEO_ENCODE_DECODE);
  *pHandle = (CUarray)a;
  return CUDA_SUCCESS;
}

} // namespace

extern "C" {

CUresult CUDAAPI cuArrayCreate(CUarray* pHandle, const CUDA_ARRAY_DESCRIPTOR* d) {
  if (!pHandle || !d) return CUDA_ERROR_INVALID_VALUE;
  CUDA_ARRAY3D_DESCRIPTOR d3;
  memset(&d3, 0, sizeof d3);
  d3.Width = d->Width, d3.Height = d->Height, d3.Format = d->Format, d3.NumChannels = d->NumChannels;
  return make3d(pHandle, &d3, 0, nullptr);
}
CUresult CUDAAPI cuArray3DCreate(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* d) { return make3d(pHandle, d, 0, nullptr); }

CUresult CUDAAPI cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR* out, CUarray a) {
  cudaChannelFormatDesc d;
  cudaExtent e;
  unsigned flags;
  if (const CUresult r = info(a, &d, &e, &flags)) return r;
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  out->Width = e.width, out->Height = e.height, out->Format = format_of(d), out->NumChannels = channel_count(d);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR* out, CUarray a) {
  cudaChannelFormatDesc d;
  cudaExtent e;
  unsigned flags;
  if (const CUresult r = info(a, &d, &e, &flags)) return r;
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  out->Width = e.width, out->Height = e.height, out->Depth = e.depth, out->Format = format_of(d), out->NumChannels = channel_count(d);
  out->Flags = flags;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuArrayDestroy(CUarray a) {
  if (!a) return CUDA_ERROR_INVALID_HANDLE;
  if (!emu::array_live((const cudaArray*)a)) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  if (emu::array_is_level((const cudaArray*)a)) return CUDA_SUCCESS; // a GB10 leaves a level of a mipmapped array
  return from(cudaFreeArray((cudaArray_t)a));
}
CUresult CUDAAPI cuArrayGetPlane(CUarray* out, CUarray a, unsigned int plane) {
  (void)plane;
  if (!a) return CUDA_ERROR_INVALID_HANDLE;
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  if (!emu::array_live((const cudaArray*)a)) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  return CUDA_ERROR_INVALID_VALUE; // the arrays here have one plane, and such an array has none
}

CUresult CUDAAPI cuMemcpyHtoA(CUarray dst, size_t offset, const void* src, size_t count) {
  CUresult e;
  unsigned char* at = bytes_at(dst, offset, count, &e);
  if (!at) return e;
  if (!src) return CUDA_ERROR_INVALID_VALUE;
  memcpy(at, src, count);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoH(void* dst, CUarray src, size_t offset, size_t count) {
  CUresult e;
  unsigned char* at = bytes_at(src, offset, count, &e);
  if (!at) return e;
  if (!dst) return CUDA_ERROR_INVALID_VALUE;
  memcpy(dst, at, count);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoA(CUarray dst, size_t offset, CUdeviceptr src, size_t count) {
  CUresult e;
  unsigned char* at = bytes_at(dst, offset, count, &e);
  if (!at) return e;
  if (!src) return CUDA_ERROR_INVALID_VALUE;
  return count ? cuMemcpyDtoH(at, src, count) : CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoD(CUdeviceptr dst, CUarray src, size_t offset, size_t count) {
  CUresult e;
  unsigned char* at = bytes_at(src, offset, count, &e);
  if (!at) return e;
  if (!dst) return CUDA_ERROR_INVALID_VALUE;
  return count ? cuMemcpyHtoD(dst, at, count) : CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoA(CUarray dst, size_t dst_offset, CUarray src, size_t src_offset, size_t count) {
  CUresult e;
  unsigned char* to = bytes_at(dst, dst_offset, count, &e);
  if (!to) return e;
  const unsigned char* from_ = bytes_at(src, src_offset, count, &e);
  if (!from_) return e;
  memmove(to, from_, count);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoAAsync(CUarray dst, size_t offset, const void* src, size_t count, CUstream) { return cuMemcpyHtoA(dst, offset, src, count); }
CUresult CUDAAPI cuMemcpyAtoHAsync(void* dst, CUarray src, size_t offset, size_t count, CUstream) { return cuMemcpyAtoH(dst, src, offset, count); }

CUresult CUDAAPI cuMipmappedArrayCreate(CUmipmappedArray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* d, unsigned int levels) {
  if (!pHandle) return CUDA_ERROR_INVALID_VALUE;
  return make3d(nullptr, d, levels, pHandle);
}
CUresult CUDAAPI cuMipmappedArrayGetLevel(CUarray* out, CUmipmappedArray m, unsigned int level) {
  if (!m) return CUDA_ERROR_INVALID_HANDLE;
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  cudaArray_t a;
  const cudaError_t e = cudaGetMipmappedArrayLevel(&a, (cudaMipmappedArray_t)m, level);
  if (e == cudaErrorContextIsDestroyed) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  if (e) return CUDA_ERROR_INVALID_VALUE;
  *out = (CUarray)a;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMipmappedArrayDestroy(CUmipmappedArray m) {
  if (!m) return CUDA_ERROR_INVALID_HANDLE;
  return from(cudaFreeMipmappedArray((cudaMipmappedArray_t)m));
}

} // extern "C"

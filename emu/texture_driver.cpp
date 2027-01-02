/* texture_driver.cpp — the five cuTexObject calls of the driver. A driver texture object is a runtime one (cudaCreateTextureObject), so each
 * path reads and destroys the objects of the other. What a GB10 answers (tests/texture_driver_objects): the description that
 * cuTexObjectGetTextureDesc gives back is the one given, flags and all, but for the border color, which it leaves; without a view,
 * cuTexObjectGetResourceViewDesc succeeds and writes nothing; cuTexObjectDestroy succeeds for 0, an object destroyed already and one never
 * made. Flags above 0x3f are refused, and CU_TRSF_SEAMLESS_CUBEMAP over an array that is no cubemap. The runtime reads CU_TRSF_READ_AS_INTEGER,
 * texels of floats and texels of 32 bits as cudaReadModeElementType. */
#include <string.h>

#include <mutex>
#include <unordered_map>

#include "cuda.h"
#include "cuda_texture_objects.h"
#include "texture_types.h"

namespace {

struct Given {
  CUDA_RESOURCE_DESC resource;
  CUDA_TEXTURE_DESC texture;
  bool has_view;
  CUDA_RESOURCE_VIEW_DESC view;
};
std::mutex lock;
std::unordered_map<CUtexObject, Given> given;

// the channels of a driver format, or false
bool channels_of(CUarray_format format, unsigned channels, cudaChannelFormatDesc* d) {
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
  default: return false;
  }
  if (channels != 1 && channels != 2 && channels != 4) return false;
  *d = cudaCreateChannelDesc(bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 2 ? bits : 0, kind);
  return true;
}
// whether the object still is one of the runtime
bool alive(CUtexObject t) {
  cudaResourceDesc r;
  return cudaGetTextureObjectResourceDesc(&r, (cudaTextureObject_t)t) == cudaSuccess;
}
CUresult from(cudaError_t e) { return e == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE; }

} // namespace

extern "C" {

CUresult CUDAAPI cuTexObjectCreate(CUtexObject* pTexObject, const CUDA_RESOURCE_DESC* pResDesc, const CUDA_TEXTURE_DESC* pTexDesc,
                                   const CUDA_RESOURCE_VIEW_DESC* pResViewDesc) {
  if (!pTexObject || !pResDesc || !pTexDesc || pResDesc->flags) return CUDA_ERROR_INVALID_VALUE;
  const CUDA_RESOURCE_DESC& rd = *pResDesc;
  const CUDA_TEXTURE_DESC& td = *pTexDesc;
  for (const CUaddress_mode m : td.addressMode)
    if (unsigned(m) > CU_TR_ADDRESS_MODE_BORDER) return CUDA_ERROR_INVALID_VALUE;
  if (unsigned(td.filterMode) > CU_TR_FILTER_MODE_LINEAR || unsigned(td.mipmapFilterMode) > CU_TR_FILTER_MODE_LINEAR || td.flags > 0x3f)
    return CUDA_ERROR_INVALID_VALUE;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  cudaChannelFormatDesc format = {};
  unsigned array_flags = 0;
  switch (rd.resType) {
  case CU_RESOURCE_TYPE_ARRAY: {
    if (!rd.res.array.hArray) return CUDA_ERROR_INVALID_VALUE;
    r.resType = cudaResourceTypeArray, r.res.array.array = (cudaArray_t)rd.res.array.hArray;
    cudaExtent e;
    if (cudaArrayGetInfo(&format, &e, &array_flags, r.res.array.array) != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
    break;
  }
  case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY: {
    if (!rd.res.mipmap.hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
    r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = (cudaMipmappedArray_t)rd.res.mipmap.hMipmappedArray;
    cudaArray_t first;
    cudaExtent e;
    if (cudaGetMipmappedArrayLevel(&first, r.res.mipmap.mipmap, 0) != cudaSuccess || cudaArrayGetInfo(&format, &e, &array_flags, first) != cudaSuccess)
      return CUDA_ERROR_INVALID_VALUE;
    break;
  }
  case CU_RESOURCE_TYPE_LINEAR:
    if (!rd.res.linear.devPtr || !channels_of(rd.res.linear.format, rd.res.linear.numChannels, &format)) return CUDA_ERROR_INVALID_VALUE;
    r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = (void*)rd.res.linear.devPtr, r.res.linear.desc = format;
    r.res.linear.sizeInBytes = rd.res.linear.sizeInBytes;
    break;
  case CU_RESOURCE_TYPE_PITCH2D:
    if (!rd.res.pitch2D.devPtr || !channels_of(rd.res.pitch2D.format, rd.res.pitch2D.numChannels, &format)) return CUDA_ERROR_INVALID_VALUE;
    r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = (void*)rd.res.pitch2D.devPtr, r.res.pitch2D.desc = format;
    r.res.pitch2D.width = rd.res.pitch2D.width, r.res.pitch2D.height = rd.res.pitch2D.height, r.res.pitch2D.pitchInBytes = rd.res.pitch2D.pitchInBytes;
    break;
  default: return CUDA_ERROR_INVALID_VALUE;
  }
  if ((td.flags & CU_TRSF_SEAMLESS_CUBEMAP) && !(array_flags & cudaArrayCubemap)) return CUDA_ERROR_INVALID_VALUE;
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = cudaTextureAddressMode(td.addressMode[i]);
  t.filterMode = cudaTextureFilterMode(td.filterMode), t.mipmapFilterMode = cudaTextureFilterMode(td.mipmapFilterMode);
  // texels of floats and of 32 bits have no normalized read
  const bool whole = (td.flags & CU_TRSF_READ_AS_INTEGER) || format.f == cudaChannelFormatKindFloat || format.x == 32;
  t.readMode = whole ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
  t.normalizedCoords = (td.flags & CU_TRSF_NORMALIZED_COORDINATES) != 0, t.sRGB = (td.flags & CU_TRSF_SRGB) != 0;
  t.disableTrilinearOptimization = (td.flags & CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION) != 0, t.seamlessCubemap = (td.flags & CU_TRSF_SEAMLESS_CUBEMAP) != 0;
  t.maxAnisotropy = td.maxAnisotropy, t.mipmapLevelBias = td.mipmapLevelBias;
  t.minMipmapLevelClamp = td.minMipmapLevelClamp, t.maxMipmapLevelClamp = td.maxMipmapLevelClamp;
  memcpy(t.borderColor, td.borderColor, sizeof t.borderColor);
  cudaResourceViewDesc v;
  memset(&v, 0, sizeof v);
  if (pResViewDesc) {
    v.format = cudaResourceViewFormat(pResViewDesc->format), v.width = pResViewDesc->width, v.height = pResViewDesc->height;
    v.depth = pResViewDesc->depth, v.firstMipmapLevel = pResViewDesc->firstMipmapLevel, v.lastMipmapLevel = pResViewDesc->lastMipmapLevel;
    v.firstLayer = pResViewDesc->firstLayer, v.lastLayer = pResViewDesc->lastLayer;
  }
  cudaTextureObject_t made;
  if (const cudaError_t e = cudaCreateTextureObject(&made, &r, &t, pResViewDesc ? &v : nullptr)) return from(e);
  Given g = {rd, td, pResViewDesc != nullptr, pResViewDesc ? *pResViewDesc : CUDA_RESOURCE_VIEW_DESC{}};
  {
    const std::lock_guard<std::mutex> hold(lock);
    given[made] = g;
  }
  *pTexObject = made;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectDestroy(CUtexObject texObject) {
  {
    const std::lock_guard<std::mutex> hold(lock);
    given.erase(texObject);
  }
  if (texObject) (void)cudaDestroyTextureObject((cudaTextureObject_t)texObject);
  return CUDA_SUCCESS; // also for 0, and for an object destroyed already or never made
}

CUresult CUDAAPI cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC* pResDesc, CUtexObject texObject) {
  if (!pResDesc || !alive(texObject)) return CUDA_ERROR_INVALID_VALUE;
  const std::lock_guard<std::mutex> hold(lock);
  const auto it = given.find(texObject);
  if (it == given.end()) return CUDA_ERROR_INVALID_VALUE; // a runtime object: not measured
  *pResDesc = it->second.resource;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC* pTexDesc, CUtexObject texObject) {
  if (!pTexDesc || !alive(texObject)) return CUDA_ERROR_INVALID_VALUE;
  const std::lock_guard<std::mutex> hold(lock);
  const auto it = given.find(texObject);
  if (it == given.end()) return CUDA_ERROR_INVALID_VALUE;
  float border[4];
  memcpy(border, pTexDesc->borderColor, sizeof border);
  *pTexDesc = it->second.texture;
  memcpy(pTexDesc->borderColor, border, sizeof border); // a GB10 leaves the border color
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC* pResViewDesc, CUtexObject texObject) {
  if (!pResViewDesc || !alive(texObject)) return CUDA_ERROR_INVALID_VALUE;
  const std::lock_guard<std::mutex> hold(lock);
  const auto it = given.find(texObject);
  if (it == given.end()) return CUDA_ERROR_INVALID_VALUE;
  if (it->second.has_view) *pResViewDesc = it->second.view;
  return CUDA_SUCCESS;
}

} // extern "C"

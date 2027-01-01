// Compile-only CUDA 13.5 Runtime array-descriptor ABI consumer.
#include <texture_types.h>

#include <cstddef>
#include <type_traits>

static_assert(sizeof(void*) == 8, "64-bit host pointer");
static_assert(sizeof(size_t) == 8, "64-bit size_t");
static_assert(sizeof(int) == 4, "32-bit int");

static_assert(sizeof(cudaChannelFormatDesc) == 20, "channel descriptor size");
static_assert(alignof(cudaChannelFormatDesc) == 4, "channel descriptor alignment");
static_assert(offsetof(cudaChannelFormatDesc, x) == 0, "channel x offset");
static_assert(offsetof(cudaChannelFormatDesc, y) == 4, "channel y offset");
static_assert(offsetof(cudaChannelFormatDesc, z) == 8, "channel z offset");
static_assert(offsetof(cudaChannelFormatDesc, w) == 12, "channel w offset");
static_assert(offsetof(cudaChannelFormatDesc, f) == 16, "channel f offset");
static_assert(std::is_same<decltype(cudaChannelFormatDesc::x), int>::value, "channel x type");
static_assert(std::is_same<decltype(cudaChannelFormatDesc::y), int>::value, "channel y type");
static_assert(std::is_same<decltype(cudaChannelFormatDesc::z), int>::value, "channel z type");
static_assert(std::is_same<decltype(cudaChannelFormatDesc::w), int>::value, "channel w type");
static_assert(std::is_same<decltype(cudaChannelFormatDesc::f), cudaChannelFormatKind>::value, "channel f type");
static_assert(std::is_enum<cudaChannelFormatKind>::value, "channel kind enum");
static_assert(std::is_same<std::underlying_type<cudaChannelFormatKind>::type, unsigned int>::value, "channel kind underlying type");
static_assert(sizeof(cudaChannelFormatKind) == 4, "channel kind size");
static_assert(alignof(cudaChannelFormatKind) == 4, "channel kind alignment");
static_assert(cudaChannelFormatKindSigned == 0, "channel signed value");
static_assert(cudaChannelFormatKindUnsigned == 1, "channel unsigned value");
static_assert(cudaChannelFormatKindFloat == 2, "channel float value");
static_assert(cudaChannelFormatKindNone == 3, "channel none value");

static_assert(std::is_same<cudaArray_t, cudaArray*>::value, "array handle type");
static_assert(std::is_same<cudaArray_const_t, const cudaArray*>::value, "const array handle type");
static_assert(std::is_same<cudaMipmappedArray_t, cudaMipmappedArray*>::value, "mipmapped array handle type");
static_assert(std::is_same<cudaMipmappedArray_const_t, const cudaMipmappedArray*>::value, "const mipmapped array handle type");

static_assert(std::is_enum<cudaResourceType>::value, "resource type enum");
static_assert(std::is_same<std::underlying_type<cudaResourceType>::type, unsigned int>::value, "resource type underlying type");
static_assert(sizeof(cudaResourceType) == 4, "resource type size");
static_assert(alignof(cudaResourceType) == 4, "resource type alignment");
static_assert(cudaResourceTypeArray == 0, "array resource value");
static_assert(cudaResourceTypeMipmappedArray == 1, "mipmapped array resource value");
static_assert(cudaResourceTypeLinear == 2, "linear resource value");
static_assert(cudaResourceTypePitch2D == 3, "pitch 2D resource value");

static_assert(sizeof(cudaResourceDesc) == 144, "resource descriptor size");
static_assert(alignof(cudaResourceDesc) == 8, "resource descriptor alignment");
static_assert(offsetof(cudaResourceDesc, resType) == 0, "resource resType offset");
static_assert(offsetof(cudaResourceDesc, res) == 8, "resource union offset");
static_assert(offsetof(cudaResourceDesc, flags) == 136, "resource flags offset");
static_assert(std::is_same<decltype(cudaResourceDesc::resType), cudaResourceType>::value, "resource resType type");
static_assert(std::is_same<decltype(cudaResourceDesc::flags), unsigned int>::value, "resource flags type");

static_assert(offsetof(cudaResourceDesc, res.array.array) == 8, "array member offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.array.array), cudaArray_t>::value, "array member type");
static_assert(offsetof(cudaResourceDesc, res.mipmap.mipmap) == 8, "mipmapped array member offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.mipmap.mipmap), cudaMipmappedArray_t>::value, "mipmapped array member type");

static_assert(offsetof(cudaResourceDesc, res.linear.devPtr) == 8, "linear device pointer offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.linear.devPtr), void*>::value, "linear device pointer type");
static_assert(offsetof(cudaResourceDesc, res.linear.desc) == 16, "linear channel descriptor offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.linear.desc), cudaChannelFormatDesc>::value, "linear channel descriptor type");
static_assert(offsetof(cudaResourceDesc, res.linear.sizeInBytes) == 40, "linear size offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.linear.sizeInBytes), size_t>::value, "linear size type");

static_assert(offsetof(cudaResourceDesc, res.pitch2D.devPtr) == 8, "pitch 2D device pointer offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.pitch2D.devPtr), void*>::value, "pitch 2D device pointer type");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.desc) == 16, "pitch 2D channel descriptor offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.pitch2D.desc), cudaChannelFormatDesc>::value, "pitch 2D channel descriptor type");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.width) == 40, "pitch 2D width offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.pitch2D.width), size_t>::value, "pitch 2D width type");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.height) == 48, "pitch 2D height offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.pitch2D.height), size_t>::value, "pitch 2D height type");
static_assert(offsetof(cudaResourceDesc, res.pitch2D.pitchInBytes) == 56, "pitch 2D pitch offset");
static_assert(std::is_same<decltype(cudaResourceDesc::res.pitch2D.pitchInBytes), size_t>::value, "pitch 2D pitch type");

static_assert(offsetof(cudaResourceDesc, res.reserved.reserved) == 8, "resource reserved offset");
static_assert(sizeof(decltype(cudaResourceDesc::res.reserved.reserved)) == 128, "resource reserved size");

int abi_probe;

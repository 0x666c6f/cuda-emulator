// CUDA 13.5 reference-only declarations for the emulator declaration-gap audit.
#include <driver_types.h>

#include <cstddef>
#include <type_traits>

static_assert(sizeof(cudaResourceViewDesc) == 112, "CUDA resource view size");
static_assert(alignof(cudaResourceViewDesc) == 8, "CUDA resource view alignment");
static_assert(offsetof(cudaResourceViewDesc, format) == 0, "CUDA resource view format offset");
static_assert(offsetof(cudaResourceViewDesc, width) == 8, "CUDA resource view width offset");
static_assert(offsetof(cudaResourceViewDesc, height) == 16, "CUDA resource view height offset");
static_assert(offsetof(cudaResourceViewDesc, depth) == 24, "CUDA resource view depth offset");
static_assert(offsetof(cudaResourceViewDesc, firstMipmapLevel) == 32, "CUDA resource view first mip offset");
static_assert(offsetof(cudaResourceViewDesc, lastMipmapLevel) == 36, "CUDA resource view last mip offset");
static_assert(offsetof(cudaResourceViewDesc, firstLayer) == 40, "CUDA resource view first layer offset");
static_assert(offsetof(cudaResourceViewDesc, lastLayer) == 44, "CUDA resource view last layer offset");
static_assert(offsetof(cudaResourceViewDesc, reserved) == 48, "CUDA resource view reserved offset");
static_assert(std::is_same<decltype(cudaResourceViewDesc::width), size_t>::value, "CUDA resource view width type");
static_assert(std::is_same<decltype(cudaResourceViewDesc::reserved), unsigned int[16]>::value, "CUDA resource view reserved type");
static_assert(cudaResViewFormatNone == 0, "CUDA resource view none value");
static_assert(cudaResViewFormatUnsignedChar1 == 1, "CUDA resource view char value");
static_assert(cudaResViewFormatUnsignedBlockCompressed7 == 34, "CUDA resource view compressed value");

static_assert(sizeof(cudaArraySparseProperties) == 48, "CUDA sparse array size");
static_assert(alignof(cudaArraySparseProperties) == 8, "CUDA sparse array alignment");
static_assert(offsetof(cudaArraySparseProperties, tileExtent) == 0, "CUDA sparse tile offset");
static_assert(offsetof(cudaArraySparseProperties, miptailFirstLevel) == 12, "CUDA sparse first mip offset");
static_assert(offsetof(cudaArraySparseProperties, miptailSize) == 16, "CUDA sparse size offset");
static_assert(offsetof(cudaArraySparseProperties, flags) == 24, "CUDA sparse flags offset");
static_assert(offsetof(cudaArraySparseProperties, reserved) == 28, "CUDA sparse reserved offset");
static_assert(std::is_same<decltype(cudaArraySparseProperties::miptailSize), unsigned long long>::value, "CUDA sparse size type");
static_assert(cudaArraySparsePropertiesSingleMipTail == 1, "CUDA sparse single mip flag");

static_assert(sizeof(cudaArrayMemoryRequirements) == 32, "CUDA array memory size");
static_assert(alignof(cudaArrayMemoryRequirements) == 8, "CUDA array memory alignment");
static_assert(offsetof(cudaArrayMemoryRequirements, size) == 0, "CUDA array memory size offset");
static_assert(offsetof(cudaArrayMemoryRequirements, alignment) == 8, "CUDA array memory alignment offset");
static_assert(offsetof(cudaArrayMemoryRequirements, reserved) == 16, "CUDA array memory reserved offset");
static_assert(std::is_same<decltype(cudaArrayMemoryRequirements::size), size_t>::value, "CUDA array memory size type");
static_assert(std::is_same<decltype(cudaArrayMemoryRequirements::reserved), unsigned int[4]>::value, "CUDA array memory reserved type");

int reference_gap_probe;

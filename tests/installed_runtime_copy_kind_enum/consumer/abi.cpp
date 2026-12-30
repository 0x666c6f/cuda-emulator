// Compile-only CUDA 13.5 Runtime copy-kind enum consumer.
// The identical source is compiled against CUDA and the relocated emulator.
#include <driver_types.h>

#include <type_traits>

static_assert(std::is_enum<cudaMemcpyKind>::value, "copy kind is enum");
static_assert(std::is_convertible<cudaMemcpyKind, int>::value, "copy kind unscoped");
static_assert(std::is_same<std::underlying_type<cudaMemcpyKind>::type, unsigned int>::value, "copy kind underlying type");
static_assert(std::is_unsigned<std::underlying_type<cudaMemcpyKind>::type>::value, "copy kind underlying signedness");
static_assert(sizeof(cudaMemcpyKind) == 4, "copy kind size");
static_assert(alignof(cudaMemcpyKind) == 4, "copy kind alignment");

static_assert(std::is_same<decltype(cudaMemcpyHostToHost), cudaMemcpyKind>::value, "host to host type");
static_assert(std::is_same<decltype(cudaMemcpyHostToDevice), cudaMemcpyKind>::value, "host to device type");
static_assert(std::is_same<decltype(cudaMemcpyDeviceToHost), cudaMemcpyKind>::value, "device to host type");
static_assert(std::is_same<decltype(cudaMemcpyDeviceToDevice), cudaMemcpyKind>::value, "device to device type");
static_assert(std::is_same<decltype(cudaMemcpyDefault), cudaMemcpyKind>::value, "default type");

static_assert(cudaMemcpyHostToHost == 0, "host to host value");
static_assert(cudaMemcpyHostToDevice == 1, "host to device value");
static_assert(cudaMemcpyDeviceToHost == 2, "device to host value");
static_assert(cudaMemcpyDeviceToDevice == 3, "device to device value");
static_assert(cudaMemcpyDefault == 4, "default value");

int abi_probe;

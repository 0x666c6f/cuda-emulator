// SPDX-License-Identifier: Apache-2.0
#ifdef API_FIRST
#include <cuda_runtime_api.h>
#include <cuda_runtime.h>
#else
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#endif

#include <cstddef>
#include <cstdio>
#include <type_traits>

using ID = cudaLaunchAttributeID;
using Value = cudaLaunchAttributeValue;
using Attribute = cudaLaunchAttribute;
static_assert(std::is_same_v<enum cudaLaunchAttributeID, ID>);
static_assert(std::is_same_v<union cudaLaunchAttributeValue, Value>);
static_assert(std::is_same_v<struct cudaLaunchAttribute_st, Attribute>);
static_assert(std::is_same_v<cudaKernelNodeAttrID, ID>);
static_assert(std::is_same_v<cudaKernelNodeAttrValue, Value>);
static_assert(std::is_same_v<decltype(Attribute::id), ID>);
static_assert(std::is_same_v<decltype(Attribute::val), Value>);
static_assert(std::is_same_v<decltype(cudaLaunchConfig_t::attrs), Attribute*>);
static_assert(std::is_standard_layout_v<Value> && std::is_standard_layout_v<Attribute>);
static_assert(std::is_trivially_copyable_v<Value> && std::is_trivially_copyable_v<Attribute>);

#ifdef WRONG_LAYOUT
// Deliberately omit the union's pointer-aligned members while retaining its size.
union LayoutValue { char pad[64]; int priority; };
struct LayoutAttribute { ID id; char pad[8 - sizeof(ID)]; LayoutValue val; };
#else
using LayoutValue = Value;
using LayoutAttribute = Attribute;
#endif

#define TYPE(field, expected) static_assert(std::is_same_v<decltype(Value::field), expected>)
TYPE(pad, char[64]);
TYPE(accessPolicyWindow, struct cudaAccessPolicyWindow);
TYPE(cooperative, int);
TYPE(syncPolicy, enum cudaSynchronizationPolicy);
TYPE(clusterSchedulingPolicyPreference, enum cudaClusterSchedulingPolicy);
TYPE(programmaticStreamSerializationAllowed, int);
TYPE(priority, int);
TYPE(memSyncDomainMap, cudaLaunchMemSyncDomainMap);
TYPE(memSyncDomain, cudaLaunchMemSyncDomain);
TYPE(sharedMemCarveout, unsigned int);
TYPE(nvlinkUtilCentricScheduling, unsigned int);
TYPE(portableClusterSizeMode, cudaLaunchAttributePortableClusterMode);
TYPE(sharedMemoryMode, cudaSharedMemoryMode);
#undef TYPE
static_assert(std::is_same_v<decltype(Value::clusterDim.x), unsigned int>);
static_assert(std::is_same_v<decltype(Value::clusterDim.y), unsigned int>);
static_assert(std::is_same_v<decltype(Value::clusterDim.z), unsigned int>);
static_assert(std::is_same_v<decltype(Value::preferredClusterDim.x), unsigned int>);
static_assert(std::is_same_v<decltype(Value::preferredClusterDim.y), unsigned int>);
static_assert(std::is_same_v<decltype(Value::preferredClusterDim.z), unsigned int>);
static_assert(std::is_same_v<decltype(Value::programmaticEvent.event), cudaEvent_t>);
static_assert(std::is_same_v<decltype(Value::programmaticEvent.flags), int>);
static_assert(std::is_same_v<decltype(Value::programmaticEvent.triggerAtBlockStart), int>);
static_assert(std::is_same_v<decltype(Value::launchCompletionEvent.event), cudaEvent_t>);
static_assert(std::is_same_v<decltype(Value::launchCompletionEvent.flags), int>);
static_assert(std::is_same_v<decltype(Value::deviceUpdatableKernelNode.deviceUpdatable), int>);
static_assert(std::is_same_v<decltype(Value::deviceUpdatableKernelNode.devNode), cudaGraphDeviceNode_t>);

int main() {
#define SIZE(T) std::printf(#T " %zu %zu\n", sizeof(T), alignof(T))
#define FIELD(T, f) std::printf(#T "." #f " %zu %zu\n", offsetof(T, f), sizeof(T::f))
#define ENUM(e) std::printf(#e " %d\n", int(e))
  SIZE(ID);
  SIZE(LayoutValue);
  SIZE(LayoutAttribute);
  FIELD(LayoutAttribute, id);
  FIELD(LayoutAttribute, pad);
  FIELD(LayoutAttribute, val);
  SIZE(cudaLaunchConfig_t);
  FIELD(cudaLaunchConfig_t, gridDim);
  FIELD(cudaLaunchConfig_t, blockDim);
  FIELD(cudaLaunchConfig_t, dynamicSmemBytes);
  FIELD(cudaLaunchConfig_t, stream);
  FIELD(cudaLaunchConfig_t, attrs);
  FIELD(cudaLaunchConfig_t, numAttrs);
  FIELD(Value, pad);
  FIELD(Value, accessPolicyWindow);
  FIELD(Value, accessPolicyWindow.base_ptr);
  FIELD(Value, accessPolicyWindow.num_bytes);
  FIELD(Value, accessPolicyWindow.hitRatio);
  FIELD(Value, accessPolicyWindow.hitProp);
  FIELD(Value, accessPolicyWindow.missProp);
  FIELD(Value, cooperative);
  FIELD(Value, syncPolicy);
  FIELD(Value, clusterDim);
  FIELD(Value, clusterDim.x);
  FIELD(Value, clusterDim.y);
  FIELD(Value, clusterDim.z);
  FIELD(Value, clusterSchedulingPolicyPreference);
  FIELD(Value, programmaticStreamSerializationAllowed);
  FIELD(Value, programmaticEvent);
  FIELD(Value, programmaticEvent.event);
  FIELD(Value, programmaticEvent.flags);
  FIELD(Value, programmaticEvent.triggerAtBlockStart);
  FIELD(Value, priority);
  FIELD(Value, memSyncDomainMap);
  FIELD(Value, memSyncDomainMap.default_);
  FIELD(Value, memSyncDomainMap.remote);
  FIELD(Value, memSyncDomain);
  FIELD(Value, preferredClusterDim);
  FIELD(Value, preferredClusterDim.x);
  FIELD(Value, preferredClusterDim.y);
  FIELD(Value, preferredClusterDim.z);
  FIELD(Value, launchCompletionEvent);
  FIELD(Value, launchCompletionEvent.event);
  FIELD(Value, launchCompletionEvent.flags);
  FIELD(Value, deviceUpdatableKernelNode);
  FIELD(Value, deviceUpdatableKernelNode.deviceUpdatable);
  FIELD(Value, deviceUpdatableKernelNode.devNode);
  FIELD(Value, sharedMemCarveout);
  FIELD(Value, nvlinkUtilCentricScheduling);
  FIELD(Value, portableClusterSizeMode);
  FIELD(Value, sharedMemoryMode);
  ENUM(cudaLaunchAttributeIgnore);
  ENUM(cudaLaunchAttributeAccessPolicyWindow);
  ENUM(cudaLaunchAttributeCooperative);
  ENUM(cudaLaunchAttributeSynchronizationPolicy);
  ENUM(cudaLaunchAttributeClusterDimension);
  ENUM(cudaLaunchAttributeClusterSchedulingPolicyPreference);
  ENUM(cudaLaunchAttributeProgrammaticStreamSerialization);
  ENUM(cudaLaunchAttributeProgrammaticEvent);
  ENUM(cudaLaunchAttributePriority);
  ENUM(cudaLaunchAttributeMemSyncDomainMap);
  ENUM(cudaLaunchAttributeMemSyncDomain);
  ENUM(cudaLaunchAttributePreferredClusterDimension);
  ENUM(cudaLaunchAttributeLaunchCompletionEvent);
  ENUM(cudaLaunchAttributeDeviceUpdatableKernelNode);
  ENUM(cudaLaunchAttributePreferredSharedMemoryCarveout);
  ENUM(cudaLaunchAttributeNvlinkUtilCentricScheduling);
  ENUM(cudaLaunchAttributePortableClusterSizeMode);
  ENUM(cudaLaunchAttributeSharedMemoryMode);
  ENUM(cudaLaunchPortableClusterModeDefault);
  ENUM(cudaLaunchPortableClusterModeRequirePortable);
  ENUM(cudaLaunchPortableClusterModeAllowNonPortable);
  ENUM(cudaClusterSchedulingPolicyDefault);
  ENUM(cudaClusterSchedulingPolicySpread);
  ENUM(cudaClusterSchedulingPolicyLoadBalancing);
  ENUM(cudaClusterSchedulingPolicyRubinDsmemLocality);
  ENUM(cudaSharedMemoryModeDefault);
  ENUM(cudaSharedMemoryModeRequirePortable);
  ENUM(cudaSharedMemoryModeAllowNonPortable);
  ENUM(cudaSharedMemoryModeAllowOversizedSharedMemory);
  ENUM(cudaSharedMemoryModePreferOversizedSharedMemory);
  ENUM(cudaKernelNodeAttributeAccessPolicyWindow);
  ENUM(cudaKernelNodeAttributeCooperative);
  ENUM(cudaKernelNodeAttributePriority);
  ENUM(cudaKernelNodeAttributeClusterDimension);
  ENUM(cudaKernelNodeAttributeClusterSchedulingPolicyPreference);
  ENUM(cudaKernelNodeAttributeMemSyncDomainMap);
  ENUM(cudaKernelNodeAttributeMemSyncDomain);
  ENUM(cudaKernelNodeAttributePreferredSharedMemoryCarveout);
  ENUM(cudaKernelNodeAttributeDeviceUpdatableKernelNode);
  ENUM(cudaKernelNodeAttributeNvlinkUtilCentricScheduling);
}

// SPDX-License-Identifier: Apache-2.0
// Launches with attributes: clusters, cooperative ones and the rest of cudaLaunchKernelEx, at once or as a node of a graph that a stream records. What a GB10 says to each value is in
// tests/launch_attributes.
#define CUDA_EMU_NO_KERNEL

#include "cluster.h"
#include "cuda_emu.h"
#include "cuda_runtime.h"
#include "device_names.h"
#include "runtime_state.h"

extern "C" {
[[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);  // there if kernels name the shared memory of the launch, which then has a place already
void* cuda_emu_launch_memory_here(size_t* bytes);
}

namespace emu::rt {
bool attribute_size(int id, size_t* bytes) {
  switch (id) {
    case cudaLaunchAttributeAccessPolicyWindow: return *bytes = 28, true;
    case cudaLaunchAttributeClusterDimension: return *bytes = 12, true;
    case cudaLaunchAttributeMemSyncDomainMap: return *bytes = 2, true;
    case cudaLaunchAttributeDeviceUpdatableKernelNode: return *bytes = 16, true;
    case cudaLaunchAttributeCooperative:
    case cudaLaunchAttributeClusterSchedulingPolicyPreference:
    case cudaLaunchAttributePriority:
    case cudaLaunchAttributeMemSyncDomain:
    case cudaLaunchAttributePreferredSharedMemoryCarveout: return *bytes = 4, true;
    default: return false;
  }
}
cudaError_t attribute_value(int id, cudaLaunchAttributeValue* v, bool node) {
  constexpr int kDomains = 4;  // cudaDevAttrMemSyncDomainCount
  switch (id) {
    case cudaLaunchAttributeAccessPolicyWindow:
    case cudaLaunchAttributeCooperative:
    case cudaLaunchAttributeClusterDimension:
    case cudaLaunchAttributeDeviceUpdatableKernelNode: return cudaSuccess;
    case cudaLaunchAttributePreferredSharedMemoryCarveout: return unsigned(v->sharedMemCarveout) <= 100 ? cudaSuccess : cudaErrorInvalidValue;
    case cudaLaunchAttributeClusterSchedulingPolicyPreference: return node || unsigned(v->clusterSchedulingPolicyPreference) <= cudaClusterSchedulingPolicyLoadBalancing ? cudaSuccess : cudaErrorInvalidValue;
    case cudaLaunchAttributePriority: return v->priority = v->priority > 0 ? 0 : v->priority < -5 ? -5 : v->priority, cudaSuccess;
    case cudaLaunchAttributeMemSyncDomainMap: return v->memSyncDomainMap.default_ < kDomains && v->memSyncDomainMap.remote < kDomains ? cudaSuccess : cudaErrorInvalidValue;
    case cudaLaunchAttributeMemSyncDomain: return unsigned(v->memSyncDomain) <= cudaLaunchMemSyncDomainRemote ? cudaSuccess : cudaErrorInvalidValue;
    case cudaLaunchAttributeNvlinkUtilCentricScheduling: return v->nvlinkUtilCentricScheduling <= 1 ? cudaSuccess : cudaErrorInvalidValue;
    case cudaLaunchAttributeIgnore:
    case cudaLaunchAttributeProgrammaticStreamSerialization:
    case cudaLaunchAttributeProgrammaticEvent:
    case cudaLaunchAttributeLaunchCompletionEvent: return node ? cudaErrorInvalidValue : cudaSuccess;
    default: return cudaErrorInvalidValue;
  }
}

LaunchWith launch_with(const LaunchAttributes& a) {
  LaunchWith with;
  if (const auto c = a.find(cudaLaunchAttributeCooperative); c != a.end()) with.cooperative = c->second.cooperative;
  if (const auto c = a.find(cudaLaunchAttributeClusterDimension); c != a.end() && (c->second.clusterDim.x || c->second.clusterDim.y || c->second.clusterDim.z)) with.clusters = true, with.cluster = dim3(c->second.clusterDim.x, c->second.clusterDim.y, c->second.clusterDim.z);
  if (const auto c = a.find(cudaLaunchAttributePreferredClusterDimension); c != a.end()) with.preferred = dim3(c->second.preferredClusterDim.x, c->second.preferredClusterDim.y, c->second.preferredClusterDim.z);
  return with;
}
cudaError_t settle_preferred(dim3 g, const LaunchWith& with) {
  const dim3 c = with.cluster, p = with.preferred;
  if (!p.x) return cudaSuccess;
  if (!with.clusters || p.x % c.x || p.y % c.y || p.z != c.z || g.x % p.x || g.y % p.y || g.z % p.z) return cudaErrorInvalidClusterSize;
  if (uint64_t(p.x) * p.y * p.z > kLargestCluster) stop("a preferred cluster of more than 12 blocks, which a GB10 may give up with cudaErrorLaunchFailure");
  return cudaSuccess;
}
cudaError_t settle(const cudaKernelNodeParams& p, LaunchWith* with) {
  if (with->cooperative) {
    cudaKernelNodeParams none = p;
    none.sharedMemBytes = 0;
    if (const cudaError_t e = kernel_types->check(none)) return e;
    if (kernel_types->check(p)) return cudaErrorCooperativeLaunchTooLarge;  // too much shared memory
  } else if (const cudaError_t e = kernel_types->check(p)) {
    return e;
  }
  if (dim3 own(0, 0, 0); kernel_types->declared(p.func, &own)) {
    if (with->clusters && (own.x != with->cluster.x || own.y != with->cluster.y || own.z != with->cluster.z)) return cudaErrorInvalidClusterSize;
    with->clusters = true, with->cluster = own;
  }
  const dim3 g = p.gridDim, c = with->cluster;
  if (with->clusters) {
    const uint64_t blocks = uint64_t(c.x) * c.y * c.z;
    if (!blocks || blocks > (non_portable_clusters(p.func) ? kLargestCluster : kPortableCluster) || g.x % c.x || g.y % c.y || g.z % c.z) return cudaErrorInvalidClusterSize;
  }
  if (const cudaError_t e = settle_preferred(g, *with)) return e;
  if (with->cooperative && uint64_t(g.x) * g.y * g.z > uint64_t(kernel_types->active(p)) * occupancy::kProcessors) return cudaErrorCooperativeLaunchTooLarge;
  return cudaSuccess;
}

void run_blocks(dim3 grid, dim3 block, size_t bytes, const LaunchWith& with, bool non_portable, std::function<void()> body) {
  const auto memory = [] {
    size_t capacity;
    void* const at = cuda_emu_launch_memory_here(&capacity);
    shared_region(at, capacity);
  };
  if (!cuda_emu_names_launch_memory) memory();
  // Blocks that wait for each other are there together, each on a host thread of its own
  const dim3 most = with.preferred.x ? with.preferred : with.cluster;
  const uint64_t together = with.cooperative ? uint64_t(grid.x) * grid.y * grid.z : with.clusters ? uint64_t(most.x) * most.y * most.z : 1;
  if (with.cooperative && with.clusters && most.x * most.y * most.z > 1) stop("a cooperative launch with clusters");
  if (together > 256) stop("a cooperative launch of more than 256 blocks");
  if (together > 1) blocks_together(uint32_t(together), cuda_emu_names_launch_memory ? std::function<void()>() : memory, 1u << 24);
  if (with.cooperative) run_cooperative_grid(grid, block, bytes, std::move(body));
  else if (with.clusters) run_grid(grid, block, with.cluster, bytes, std::move(body), non_portable, with.preferred);
  else run_grid(grid, block, bytes, std::move(body));
  if (together > 1) blocks_together(1);
}

static cudaError_t launch(const cudaKernelNodeParams& p, cudaStream_t stream, const cudaLaunchAttribute* given, unsigned count) {
  if (launching() || in_host_callback()) return cudaErrorNotPermitted;
  if (!p.func) return cudaErrorInvalidDeviceFunction;
  if (!kernel_types || !kernel_types->known(p.func)) return cudaErrorInvalidResourceHandle;
  if (const cudaError_t e = ensure_initialized()) return e;
  if (const cudaError_t e = validate_stream(stream)) return e;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const bool records = stream && cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
  LaunchAttributes attributes;
  for (unsigned i = 0; i < count; i++) {
    const int id = given[i].id;
    cudaLaunchAttributeValue v = given[i].val;
    if (id == cudaLaunchAttributePreferredClusterDimension) {
      const auto& d = v.preferredClusterDim;
      if (!d.x && !d.y && !d.z) continue;
      if (!d.x || !d.y || !d.z) return cudaErrorInvalidClusterSize;
      attributes[id] = v;
      continue;
    }
    if (const cudaError_t e = attribute_value(id, &v, false)) return e;
    if (id == cudaLaunchAttributeDeviceUpdatableKernelNode) {
      if (!records) return cudaErrorNotSupported;
      if (v.deviceUpdatableKernelNode.devNode) return cudaErrorInvalidValue;
    }
    if (id == cudaLaunchAttributeProgrammaticEvent || id == cudaLaunchAttributeLaunchCompletionEvent)
      if (const cudaError_t e = event_of_launch(id == cudaLaunchAttributeProgrammaticEvent ? v.programmaticEvent.event : v.launchCompletionEvent.event)) return e;
    if (id != cudaLaunchAttributeIgnore) attributes[id] = v;
  }
  bool recorded = false;
  if (const cudaError_t e = record_kernel(stream, p, &recorded, attributes)) return e;
  if (recorded) {
    for (unsigned i = 0; i < count; i++)  // CUDA writes into the attribute of the program
      if (given[i].id == cudaLaunchAttributeDeviceUpdatableKernelNode) const_cast<cudaLaunchAttribute&>(given[i]).val.deviceUpdatableKernelNode.devNode = attributes[given[i].id].deviceUpdatableKernelNode.devNode;
    return cudaSuccess;
  }
  LaunchWith with = launch_with(attributes);
  if (const cudaError_t e = settle(p, &with)) return e;
  if (const cudaError_t e = kernel_types->run(p, with)) return e;
  for (const int id : {int(cudaLaunchAttributeProgrammaticEvent), int(cudaLaunchAttributeLaunchCompletionEvent)})
    if (const auto a = attributes.find(id); a != attributes.end())
      if (const cudaError_t e = cudaEventRecord(id == cudaLaunchAttributeProgrammaticEvent ? a->second.programmaticEvent.event : a->second.launchCompletionEvent.event, stream)) return e;
  return cudaSuccess;
}
cudaError_t launch_kernel(const cudaKernelNodeParams& p, cudaStream_t stream, const cudaLaunchAttribute* attributes, unsigned count) { return record_error(launch(p, stream, attributes, count)); }
}  // namespace emu::rt

namespace emu { bool objects_cooperative_launch(const void* kernel, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream, cudaError_t* answer); }
/* cudaLaunchCooperativeKernel of launch_memory.cpp (#1384) asks this first: a kernel that this file can launch runs as a launch with the cooperative
 * attribute, whose checks count its registers and shared memory (tests/launch_attributes, tests/nvcc_objects); false for any other kernel, which
 * launch_memory.cpp answers as before. */
bool emu::objects_cooperative_launch(const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream, cudaError_t* answer) {
  if (!f || !rt::kernel_types || !rt::kernel_types->known(f)) return false;
  cudaLaunchAttribute all{};
  all.id = cudaLaunchAttributeCooperative, all.val.cooperative = 1;
  *answer = rt::launch_kernel({const_cast<void*>(f), grid, block, unsigned(shared), args, nullptr}, stream, &all, 1);
  return true;
}

/* By the names of the C functions, for kernels of C++ and those of nvcc's objects */
extern "C" {
// cudaLaunchCooperativeKernel itself is in launch_memory.cpp (#1384), with the checks of a GB10.
cudaError_t cudaLaunchCooperativeKernel_ptsz(const void* f, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) {
  return cudaLaunchCooperativeKernel(f, grid, block, arguments, shared, stream ? stream : cudaStreamPerThread);
}
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* f, void** arguments) {
  if (!c || (c->numAttrs && !c->attrs)) return emu::rt::record_error(cudaErrorInvalidValue);
  return emu::rt::launch_kernel({const_cast<void*>(f), c->gridDim, c->blockDim, unsigned(c->dynamicSmemBytes), arguments, nullptr}, c->stream, c->attrs, c->numAttrs);
}
cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* c, const void* f, void** arguments) {
  if (!c) return emu::rt::record_error(cudaErrorInvalidValue);
  cudaLaunchConfig_t mine = *c;
  if (!mine.stream) mine.stream = cudaStreamPerThread;
  return cudaLaunchKernelExC(&mine, f, arguments);
}
}

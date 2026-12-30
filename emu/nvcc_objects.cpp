// SPDX-License-Identifier: Apache-2.0
// The functions that objects of nvcc call: they bring PTX, the names of kernels and variables, and launches. docs/NVCC_OBJECTS.md
#define CUDA_EMU_NO_KERNEL
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cluster.h"
#include "cuda_emu.h"
#include "cuda_profiler_api.h"
#include "device_names.h"
#include "last_error.h"
#include "ptx_modules.h"
#include "runtime_state.h"

#undef cudaLaunchKernel

namespace emu {
namespace {
constexpr size_t kUnit = sizeof(max_align_t);

/* What a program gets from one source: its PTX, and where its variables are. A variable of the device lies in the one of the host that has its name, as in the emulator's own C++, so
 * every function that takes a symbol knows its place. */
struct Binary {
  std::string text;
  std::vector<rt::PtxKernel> kernels;
  std::map<std::string, std::vector<unsigned char>> begins;     // values of variables that nothing has registered yet
  std::map<std::string, void*> variables;
  std::vector<std::unique_ptr<max_align_t[]>> memory;           // of variables that the host has no name for
};
struct Registered {
  const Binary* binary;
  const rt::PtxKernel* kernel;
};
struct All {
  std::mutex mutex;
  std::map<const void*, Registered> kernels;  // by the address of the function of the host
  std::map<const void*, std::pair<void*, size_t>> symbols;  // by the address of the variable of the host
  const rt::KernelTypes* others = nullptr;    // the kernels of the emulator's own C++ in the same program
};
All& all() {
  static All* const one = new All;  // destructors of the program still come here
  return *one;
}

/* The container of nvcc: a head of 16 bytes and entries, each with a head of its own. An entry of kind 1 is PTX. */
template <class T>
T at(const unsigned char* p, size_t offset) {
  T v;
  memcpy(&v, p + offset, sizeof v);
  return v;
}
std::string ptx_of(const unsigned char* fat) {
  if (at<uint32_t>(fat, 0) != 0xBA55ED50u) stop("an object of nvcc with device code in a form that is not known");
  const unsigned char *p = fat + at<uint16_t>(fat, 6), *const end = p + at<uint64_t>(fat, 8);
  std::string best;
  uint32_t newest = 0;
  bool packed = false;
  while (p < end) {
    const uint32_t head = at<uint32_t>(p, 4), arch = at<uint32_t>(p, 28);
    const uint64_t size = at<uint64_t>(p, 8);
    if (at<uint16_t>(p, 0) == 1 && arch <= 121 && arch >= newest) {
      if (strncmp(reinterpret_cast<const char*>(p + head) + strspn(reinterpret_cast<const char*>(p + head), " \n\r\t"), ".version", 8) &&
          strncmp(reinterpret_cast<const char*>(p + head), "//", 2))
        packed = true;
      else
        best.assign(reinterpret_cast<const char*>(p + head), strnlen(reinterpret_cast<const char*>(p + head), size)), newest = arch, packed = false;
    }
    p += head + size;
  }
  if (packed && best.empty()) stop("an object of nvcc with compressed PTX: compile with -no-compress");
  if (best.empty()) stop("an object of nvcc without PTX for a GB10: compile with -gencode arch=compute_121a,code=compute_121a -no-compress");
  return best;
}

/* Without a fault: the system refuses to put a byte there */
bool writable(char* p) {
  int ends[2];
  if (pipe(ends)) return false;
  const bool yes = write(ends[1], p, 1) == 1 && read(ends[0], p, 1) == 1;
  close(ends[0]), close(ends[1]);
  return yes;
}

void* variable(Binary& binary, const std::string& name) {
  const auto there = binary.variables.find(name);
  if (there != binary.variables.end()) return there->second;
  const auto begins = binary.begins.find(name);
  if (begins == binary.begins.end()) return nullptr;
  const std::vector<unsigned char>& bytes = begins->second;
  binary.memory.emplace_back(new max_align_t[bytes.size() / kUnit + 17]{});  // 128 bytes are the largest alignment that nvcc gives
  auto* place = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(binary.memory.back().get()) + 127) / 128 * 128);
  memcpy(place, bytes.data(), bytes.size());
  return binary.variables[name] = place;
}

bool find(const void* function, Registered* to = nullptr) {
  All& a = all();
  const std::lock_guard<std::mutex> lock(a.mutex);
  const auto k = a.kernels.find(function);
  if (k == a.kernels.end()) return false;
  if (to) *to = k->second;
  return true;
}
rt::ModuleLaunch launch_of(const Registered& k, const cudaKernelNodeParams& p) {
  const auto global = [](const void* module, const char* name) { return variable(*static_cast<Binary*>(const_cast<void*>(module)), name); };
  return {k.binary, k.binary->text.c_str(), k.kernel->name.c_str(), {p.gridDim.x, p.gridDim.y, p.gridDim.z}, {p.blockDim.x, p.blockDim.y, p.blockDim.z}, p.sharedMemBytes, p.kernelParams, global};
}

/* The bytes of the kernel's own shared variables */
size_t own_shared(const void* f) {
  Registered k;
  if (!find(f, &k)) return 0;
  const long own = rt::shared_of_module(launch_of(k, {const_cast<void*>(f), dim3(1), dim3(1), 0, nullptr, nullptr}));
  return own > 0 ? size_t(own) : 0;
}
int most_shared(const void* f) { return occupancy::most_shared(f, nullptr, int(own_shared(f))); }

/* What kernel_types.h does for kernels of the emulator's own C++ */
bool known(const void* f) { return find(f) || (all().others && all().others->known(f)); }
bool fits(const cudaKernelNodeParams& p) {
  const dim3 g = p.gridDim, b = p.blockDim;
  return g.x && g.y && g.z && g.x <= 0x7FFFFFFFu && g.y <= 65535 && g.z <= 65535 && b.x && b.y && b.z && b.x <= 1024 && b.y <= 1024 && b.z <= 64 && b.x * b.y * b.z <= 1024;
}
cudaError_t check(const cudaKernelNodeParams& p) {
  Registered k;
  if (!find(p.func, &k)) return all().others ? all().others->check(p) : cudaErrorInvalidValue;
  if (!fits(p) || p.sharedMemBytes > size_t(most_shared(p.func))) return cudaErrorInvalidValue;
  if (p.extra) return cudaErrorNotSupported;
  return k.kernel->sizes.empty() || p.kernelParams ? cudaSuccess : cudaErrorInvalidValue;
}
struct Kept {
  std::vector<max_align_t> bytes;
  std::vector<void*> places;
  void* other = nullptr;
};
void* keep(cudaKernelNodeParams* p) {
  Registered k;
  auto kept = std::make_unique<Kept>();
  if (!find(p->func, &k)) {
    kept->other = all().others->keep(p);
    return kept.release();
  }
  size_t units = 0;
  for (size_t n : k.kernel->sizes) units += n / kUnit + 1;
  kept->bytes.resize(units), units = 0;
  for (size_t i = 0; i < k.kernel->sizes.size(); i++) {
    kept->places.push_back(&kept->bytes[units]);
    memcpy(kept->places[i], p->kernelParams[i], k.kernel->sizes[i]);
    units += k.kernel->sizes[i] / kUnit + 1;
  }
  p->kernelParams = kept->places.data();
  return kept.release();
}
void drop(void* p) {
  Kept* const kept = static_cast<Kept*>(p);
  if (kept->other) all().others->drop(kept->other);
  delete kept;
}
cudaError_t run_with(const cudaKernelNodeParams& p, bool cooperative, dim3 cluster) {
  Registered k;
  find(p.func, &k);
  rt::ModuleLaunch launch = launch_of(k, p);
  launch.cooperative = cooperative, launch.non_portable = non_portable_clusters(p.func);
  launch.cluster[0] = cluster.x, launch.cluster[1] = cluster.y, launch.cluster[2] = cluster.z;
  const CUresult r = rt::run_module(launch);
  if (r == CUDA_ERROR_NOT_SUPPORTED) stop("a kernel of nvcc without C++ of its PTX: link the program with tools/emu_nvcc.py, or set CUDA_EMULATOR_PTX");
  return cudaError_t(r);
}
void run(const cudaKernelNodeParams& p) {
  if (!find(p.func)) return all().others->run(p);
  if (run_with(p, false, dim3(0, 0, 0)) != cudaSuccess) stop("a kernel with more shared memory than a block of a GB10 has");
}
bool write(const cudaKernelNodeParams& p, size_t offset, const void* value, size_t bytes) {
  Registered k;
  if (!find(p.func, &k)) return all().others->write(p, offset, value, bytes);
  size_t end = 0;
  for (size_t i = 0; i < k.kernel->sizes.size(); i++) {
    const size_t at = k.kernel->offsets[i], size = k.kernel->sizes[i], from = std::max(offset, at), to = std::min(offset + bytes, at + size);
    if (value && from < to) memcpy(static_cast<char*>(p.kernelParams[i]) + (from - at), static_cast<const char*>(value) + (from - offset), to - from);
    end = at + size;
  }
  return offset <= end && bytes <= end - offset;
}
const rt::KernelTypes hooks{known, check, keep, drop, run, write};

int symbol(const void* host, void** place, size_t* size) {
  All& a = all();
  const std::lock_guard<std::mutex> lock(a.mutex);
  const auto s = a.symbols.find(host);
  if (s == a.symbols.end()) return a.others ? 0 : -1;
  *place = s->second.first, *size = s->second.second;
  return 1;
}

/* A launch that is no node: cudaLaunchCooperativeKernel and cudaLaunchKernelExC */
cudaError_t launch_with(const cudaKernelNodeParams& p, cudaStream_t stream, bool cooperative, dim3 cluster) {
  if (launching() || rt::in_host_callback()) return rt::record_error(cudaErrorNotPermitted);
  if (!p.func || !find(p.func)) return rt::record_error(p.func ? cudaErrorInvalidResourceHandle : cudaErrorInvalidDeviceFunction);
  if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread)
    if (const cudaError_t e = rt::validate_stream(stream)) return rt::record_error(e);
  if (const cudaError_t e = check(p)) return rt::record_error(e);
  if (cluster.x) {
    const uint64_t blocks = uint64_t(cluster.x) * cluster.y * cluster.z;
    if (!blocks || blocks > (non_portable_clusters(p.func) ? kLargestCluster : kPortableCluster) || p.gridDim.x % cluster.x || p.gridDim.y % cluster.y || p.gridDim.z % cluster.z)
      return rt::record_error(cudaErrorInvalidClusterSize);
  }
  if (cooperative) {
    const int each = occupancy::active(p.func, int(p.blockDim.x * p.blockDim.y * p.blockDim.z), p.sharedMemBytes, own_shared(p.func));
    if (uint64_t(p.gridDim.x) * p.gridDim.y * p.gridDim.z > uint64_t(each) * occupancy::kProcessors) return rt::record_error(cudaErrorCooperativeLaunchTooLarge);
  }
  return rt::record_error(run_with(p, cooperative, cluster));
}
cudaKernelNodeParams node(const void* f, dim3 grid, dim3 block, size_t shared, void** arguments) { return {const_cast<void*>(f), grid, block, unsigned(shared), arguments, nullptr}; }
}  // namespace
}  // namespace emu

using namespace emu;

static void** binary_of(std::string text) {
  Binary* const binary = new Binary;  // for the whole run: the program can launch until its last destructor
  binary->text = std::move(text);
  std::vector<rt::PtxVariable> variables;
  if (!rt::read_ptx(binary->text.c_str(), binary->kernels, variables)) stop("an object of nvcc with PTX that cannot be read");
  for (rt::PtxVariable& v : variables) binary->begins.emplace(std::move(v.name), std::move(v.bytes));
  if (rt::kernel_types != &hooks) all().others = rt::kernel_types, rt::kernel_types = &hooks;
  rt::symbol_of = symbol;
  return reinterpret_cast<void**>(binary);
}

extern "C" {
/* For sources of -rdc=true: tools/emu_nvcc.py joins their PTX, and gives each a function that comes here. All kernels and variables belong to the one text. */
void cuda_emu_linked_binary(void (*registers)(void**), const char* text) {
  static void** const handle = binary_of(text);
  registers(handle);
}
void** __cudaRegisterFatBinary(void* wrapper) {
  struct Wrapper {
    uint32_t magic, version;
    const unsigned char* data;
    void* more;
  };
  const Wrapper& w = *static_cast<const Wrapper*>(wrapper);
  if (w.magic != 0x466243B1u) stop("an object of nvcc with device code in a form that is not known");
  return binary_of(ptx_of(w.data));
}
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
char __cudaInitModule(void**) { return 1; }

void __cudaRegisterFunction(void** handle, const char* host, char*, const char* name, int, uint3*, uint3*, dim3*, dim3*, int*) {
  const Binary* const binary = reinterpret_cast<Binary*>(handle);
  for (const rt::PtxKernel& k : binary->kernels)
    if (k.name == name) {
      const std::lock_guard<std::mutex> lock(all().mutex);
      all().kernels[host] = {binary, &k};
      return;
    }
  stop("an object of nvcc names a kernel that its PTX does not have");
}
/* A variable of the device lies in the memory that nvcc's object has under its name for the host */
void __cudaRegisterVar(void** handle, char* host, char*, const char* name, int, size_t size, int, int) {
  Binary& binary = *reinterpret_cast<Binary*>(handle);
  const auto begins = binary.begins.find(name);
  if (begins == binary.begins.end()) return;  // nvcc leaves out a variable that no kernel names
  if (begins->second.size() != size) stop("an object of nvcc names a variable with another size than in its PTX");
  // A constant of the host can lie in memory that is only for reading. It has its value already, or the kernels get a place of their own
  void* place = host;
  if (memcmp(host, begins->second.data(), size)) {
    if (writable(host)) memcpy(host, begins->second.data(), size);
    else place = variable(binary, name);
  }
  binary.variables[name] = place;
  const std::lock_guard<std::mutex> lock(all().mutex);
  all().symbols[host] = {place, size};
}
/* A managed one is behind a pointer that the program follows */
void __cudaRegisterManagedVar(void** handle, void** pointer, char*, const char* name, int, size_t size, int, int) {
  void* const place = variable(*reinterpret_cast<Binary*>(handle), name);
  if (!place) stop("an object of nvcc names a managed variable that its PTX does not have");
  *pointer = place;
  const std::lock_guard<std::mutex> lock(all().mutex);
  all().symbols[place] = {place, size};
}
void __cudaRegisterTexture(void**, const void*, const void**, const char*, int, int, int) { stop("a texture reference: CUDA 12 took them out"); }
void __cudaRegisterSurface(void**, const void*, const void**, const char*, int, int) { stop("a surface reference: CUDA 12 took them out"); }

/* The kernel that a stub launches is known by the stub's own address */
cudaError_t __cudaGetKernel(cudaKernel_t* kernel, const void* host) {
  *kernel = reinterpret_cast<cudaKernel_t>(const_cast<void*>(host));
  return cudaSuccess;
}
cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) {
  return cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, arguments, shared, stream);
}
cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) {
  return cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, arguments, shared, stream ? stream : cudaStreamPerThread);
}

/* What the headers of the emulator have as templates, for the addresses that objects of nvcc give */
cudaError_t objects_cooperative(const void* f, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) __asm__("cudaLaunchCooperativeKernel");
cudaError_t objects_cooperative(const void* f, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) {
  return launch_with(node(f, grid, block, shared, arguments), stream, true, dim3(0, 0, 0));
}
cudaError_t objects_cooperative_thread(const void* f, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) __asm__("cudaLaunchCooperativeKernel_ptsz");
cudaError_t objects_cooperative_thread(const void* f, dim3 grid, dim3 block, void** arguments, size_t shared, cudaStream_t stream) {
  return launch_with(node(f, grid, block, shared, arguments), stream ? stream : cudaStreamPerThread, true, dim3(0, 0, 0));
}
cudaError_t objects_config(const cudaLaunchConfig_t* config, const void* f, void** arguments) __asm__("cudaLaunchKernelExC");
cudaError_t objects_config(const cudaLaunchConfig_t* config, const void* f, void** arguments) {
  if (!config || (config->numAttrs && !config->attrs)) return rt::record_error(cudaErrorInvalidValue);
  dim3 cluster(0, 0, 0);
  bool cooperative = false;
  for (unsigned i = 0; i < config->numAttrs; i++) {
    const auto& value = config->attrs[i].val;
    switch (config->attrs[i].id) {
      case cudaLaunchAttributeProgrammaticStreamSerialization:
      case cudaLaunchAttributePriority: break;
      case cudaLaunchAttributeClusterDimension: cluster = dim3(value.clusterDim.x, value.clusterDim.y, value.clusterDim.z); break;
      case cudaLaunchAttributeCooperative: cooperative = value.cooperative; break;
      default: stop("cudaLaunchKernelExC with an attribute that the emulator does not have for kernels of nvcc");
    }
  }
  const cudaKernelNodeParams p = node(f, config->gridDim, config->blockDim, config->dynamicSmemBytes, arguments);
  if (!cluster.x && !cooperative) return cudaLaunchKernel(f, p.gridDim, p.blockDim, arguments, config->dynamicSmemBytes, config->stream);
  return launch_with(p, config->stream, cooperative, cluster);
}
cudaError_t objects_config_thread(const cudaLaunchConfig_t* config, const void* f, void** arguments) __asm__("cudaLaunchKernelExC_ptsz");
cudaError_t objects_config_thread(const cudaLaunchConfig_t* config, const void* f, void** arguments) {
  if (!config) return rt::record_error(cudaErrorInvalidValue);
  cudaLaunchConfig_t mine = *config;
  if (!mine.stream) mine.stream = cudaStreamPerThread;
  return objects_config(&mine, f, arguments);
}
cudaError_t objects_get_attributes(cudaFuncAttributes* to, const void* f) __asm__("cudaFuncGetAttributes");
cudaError_t objects_get_attributes(cudaFuncAttributes* to, const void* f) {
  if (!find(f)) return rt::record_error(cudaErrorInvalidResourceHandle);
  const cudaError_t e = cudaFuncGetAttributes<const void>(to, f);
  if (!e) to->sharedSizeBytes = own_shared(f), to->maxDynamicSharedSizeBytes = most_shared(f);
  return e;
}
cudaError_t objects_set_attribute(const void* f, cudaFuncAttribute attribute, int value) __asm__("cudaFuncSetAttribute");
cudaError_t objects_set_attribute(const void* f, cudaFuncAttribute attribute, int value) {
  if (!find(f)) return rt::record_error(cudaErrorInvalidResourceHandle);
  if (attribute == cudaFuncAttributeNonPortableClusterSizeAllowed) return non_portable_clusters(f, value != 0), cudaSuccess;
  return cudaFuncSetAttribute<const void>(f, attribute, value);
}
cudaError_t objects_active(int* blocks, const void* f, int threads, size_t bytes) __asm__("cudaOccupancyMaxActiveBlocksPerMultiprocessor");
cudaError_t objects_active(int* blocks, const void* f, int threads, size_t bytes) {
  if (!find(f)) return rt::record_error(cudaErrorInvalidResourceHandle);
  if (!blocks || threads < 1) return rt::record_error(cudaErrorInvalidValue);
  *blocks = occupancy::active(f, threads, bytes, own_shared(f));
  return cudaSuccess;
}
cudaError_t objects_active_flags(int* blocks, const void* f, int threads, size_t bytes, unsigned flags) __asm__("cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
cudaError_t objects_active_flags(int* blocks, const void* f, int threads, size_t bytes, unsigned flags) {
  return flags > 1 ? rt::record_error(cudaErrorInvalidValue) : objects_active(blocks, f, threads, bytes);
}
cudaError_t objects_available(size_t* bytes, const void* f, int blocks, int threads) __asm__("cudaOccupancyAvailableDynamicSMemPerBlock");
cudaError_t objects_available(size_t* bytes, const void* f, int blocks, int threads) {
  if (!find(f)) return rt::record_error(cudaErrorInvalidResourceHandle);
  const cudaError_t e = cudaOccupancyAvailableDynamicSMemPerBlock<const void>(bytes, f, blocks, threads);
  if (!e) {
    const size_t own = own_shared(f), all = occupancy::kMemory / blocks / 128 * 128;
    *bytes = std::min(size_t(most_shared(f)), all > own ? all - own : 0);
  }
  return e;
}
cudaError_t objects_device_attribute(int* value, cudaDeviceAttr attribute, int device) __asm__("cudaDeviceGetAttribute");
cudaError_t objects_device_attribute(int* value, cudaDeviceAttr attribute, int device) { return cudaDeviceGetAttribute(value, attribute, device); }
cudaError_t objects_properties(cudaDeviceProp* to, int device) __asm__("cudaGetDeviceProperties");
cudaError_t objects_properties(cudaDeviceProp* to, int device) { return cudaGetDeviceProperties(to, device); }
cudaError_t objects_last_error() __asm__("cudaGetLastError");
cudaError_t objects_last_error() { return cudaGetLastError(); }
cudaError_t objects_peek_error() __asm__("cudaPeekAtLastError");
cudaError_t objects_peek_error() { return cudaPeekAtLastError(); }
cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }
}

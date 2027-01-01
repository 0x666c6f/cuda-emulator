// SPDX-License-Identifier: Apache-2.0
// Which C++ belongs to a PTX module, how it is made when there is none, and its launches. docs/PTX_MODULES.md
#define CUDA_EMU_NO_KERNEL
#include "ptx_modules.h"
#include "runtime_state.h"

#include <algorithm>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "cluster.h"
#include "cuda_emu.h"
#include "cuda_runtime.h"
#include "device_launch.h"
#include "device_names.h"

extern "C" {
[[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);
void* cuda_emu_launch_memory_here(size_t* bytes);
[[gnu::weak]] extern const char cuda_emu_ptx_tool[];  // the command, in a program that tools/emu_nvcc.py has linked
}

namespace emu {
namespace ptx_module {
namespace {
uint64_t hash(const char* text) {  // FNV-1a, as in tools/ptx_module.py
  uint64_t h = 1469598103934665603ull;
  for (; *text; text++) h = (h ^ static_cast<unsigned char>(*text)) * 1099511628211ull;
  return h;
}
struct Images {
  std::mutex mutex;
  std::vector<const Image*> linked;                // made ahead, and in the program
  std::map<const void*, const Image*> of;          // that of a module
  const Image* fresh = nullptr;                    // the one that a library has just brought
};
Images& images() {
  static Images all;
  return all;
}
thread_local bool in_dlopen = false;
[[noreturn]] void refuse(const std::string& why) { stop(why.c_str()); }

/* Runs the tool and the compiler that CUDA_EMULATOR_PTX names, `python3 .../ptx_module.py`, and loads what they make. Each module gets a library of its own, as it has its own variables. */
const Image* made(const char* text) {
  const char* tool = getenv("CUDA_EMULATOR_PTX");
  if (!tool) tool = cuda_emu_ptx_tool;
  if (!tool || !*tool) return nullptr;
  const char* const root = getenv("TMPDIR");
  std::string folder = std::string(root && *root ? root : "/tmp") + "/emu-ptx-XXXXXX";
  if (!mkdtemp(folder.data())) refuse("a PTX module needs a folder in TMPDIR");
  const std::string ptx = folder + "/module.ptx", library = folder + "/module.so";
  FILE* const file = fopen(ptx.c_str(), "w");
  if (!file || fputs(text, file) < 0 || fclose(file)) refuse("a PTX module cannot be written to " + folder);
  const std::string command = std::string(tool) + " " + ptx + " --library " + library;
  const int failed = system(command.c_str());
  images().fresh = nullptr;
  in_dlopen = true;
  void* const handle = failed ? nullptr : dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
  in_dlopen = false;
  remove(ptx.c_str()), remove(library.c_str()), rmdir(folder.c_str());
  if (failed) refuse("no C++ for a PTX module: " + command);
  if (!handle || !images().fresh) refuse(std::string("a PTX module does not load. Link the program with -rdynamic and the whole library of the emulator: ") + (handle ? "" : dlerror()));
  return images().fresh;
}
const Image* image_of(const rt::ModuleLaunch& launch) {
  Images& all = images();
  const std::lock_guard<std::mutex> lock(all.mutex);
  const Image*& image = all.of[launch.module];
  const uint64_t text = hash(launch.text);
  if (image && image->text == text) return image;
  image = nullptr;
  for (const Image* one : all.linked)
    if (one->text == text) {
      for (const auto& [module, other] : all.of)
        if (other == one && module != launch.module && one->globals->name) refuse("two modules of one PTX text that is linked with the program: they would share its variables. Set CUDA_EMULATOR_PTX");
      image = one;
    }
  if (!image) image = made(launch.text);
  if (image) {
    for (const Global* g = image->globals; g->name; g++) *g->at = static_cast<unsigned char*>(launch.global(launch.module, g->name));
    image->names();
  }
  return image;
}
}  // namespace

thread_local Workspace* workspace = nullptr;
thread_local bool plain_shared = false;
uint64_t global_time(uint32_t sleep) {
  static std::atomic<uint64_t> slept{0};
  if (sleep) sleep_lane(sleep), slept += sleep;
  else clock_cycles();  // a turn for the others, as a loop may wait for a time
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()) + slept;
}

namespace {
template <class T>
T argument(const unsigned char* at) {
  T v;
  memcpy(&v, at, sizeof v);
  return v;
}
const char* text_at(const unsigned char* parameter) { return reinterpret_cast<const char*>(uintptr_t(argument<uint64_t>(parameter))); }
}  // namespace

/* The arguments lie in a buffer, each at a multiple of its size: 8 bytes for numbers with `l` or `ll`, for `%s`, `%p` and `double`, and 4 for others. The result is the number of them. */
void system_vprintf(unsigned char* result, unsigned char* const* parameter) {
  const char* format = text_at(parameter[0]);
  const unsigned char* const start = reinterpret_cast<const unsigned char*>(text_at(parameter[1]));
  size_t at = 0;
  int32_t count = 0;
  const auto next = [&](size_t size) {
    at = (at + size - 1) / size * size;
    const uint64_t v = size == 8 ? argument<uint64_t>(start + at) : argument<uint32_t>(start + at);
    at += size, count++;
    return v;
  };
  std::string out;
  while (*format) {
    if (*format != '%' || format[strspn(format + 1, "-+ #0123456789.") + 1] == '*') {  // a width from an argument is text on a GB10
      out += *format++;
      continue;
    }
    if (format[1] == '%') {
      out += '%', format += 2;
      continue;
    }
    std::string one = "%";
    bool wide = false;
    for (format++; *format && strchr("-+ #0123456789.hl", *format); format++) {
      if (*format == 'l') wide = true;
      else if (*format != 'h') one += *format;
      else if (format[1] == 'h') one += "hh", format++;
      else one += 'h';
    }
    char piece[2048] = "";
    const char kind = *format;
    if (!kind) break;
    format++;
    if (strchr("diouxXc", kind)) {
      if (wide) one += "ll";
      one += kind;
      if (wide) snprintf(piece, sizeof piece, one.c_str(), static_cast<long long>(next(8)));
      else snprintf(piece, sizeof piece, one.c_str(), int(uint32_t(next(4))));
    } else if (strchr("eEfFgGaA", kind)) {
      one += kind;
      const uint64_t v = next(8);
      snprintf(piece, sizeof piece, one.c_str(), argument<double>(reinterpret_cast<const unsigned char*>(&v)));
    } else if (kind == 's') {  // of any length
      one += 's';
      const char* const s = reinterpret_cast<const char*>(uintptr_t(next(8)));
      if (!s) stop("printf of a null string in a PTX module");
      std::vector<char> room(size_t(snprintf(nullptr, 0, one.c_str(), s)) + 1);
      snprintf(room.data(), room.size(), one.c_str(), s);
      out += room.data();
    } else if (kind == 'p') {
      one += 'p';
      snprintf(piece, sizeof piece, one.c_str(), reinterpret_cast<void*>(uintptr_t(next(8))));
    } else {
      stop((std::string("printf in a PTX module: %") + kind).c_str());
    }
    out += piece;
  }
  fwrite(out.data(), 1, out.size(), stdout);
  if (result) memcpy(result, &count, 4);
}
/* The heap of kernels is the host's. What it gives stays for later launches, as on a device. */
void system_malloc(unsigned char* result, unsigned char* const* parameter) {
  const uint64_t at = uint64_t(uintptr_t(malloc(argument<uint64_t>(parameter[0]))));
  if (result) memcpy(result, &at, 8);
}
void system_free(unsigned char*, unsigned char* const* parameter) { free(reinterpret_cast<void*>(uintptr_t(argument<uint64_t>(parameter[0])))); }
void system_cudaGraphSetConditional(unsigned char*, unsigned char* const* parameter) {
  if (!rt::set_condition(argument<uint64_t>(parameter[0]), argument<uint32_t>(parameter[1]))) stop("cudaGraphSetConditional: the graph that runs has no conditional node with this handle, or no graph runs");
}
void system_assertfail(unsigned char*, unsigned char* const* parameter) {
  stop((std::string(text_at(parameter[1])) + ":" + std::to_string(argument<uint32_t>(parameter[2])) + ": " + text_at(parameter[3]) + ": Assertion `" + text_at(parameter[0]) + "` failed.").c_str());
}

namespace {
/* A launch that a kernel prepares: CUDA gives it a buffer for the parameters, and the kernel writes them there */
struct Prepared {
  const Kernel* kernel;
  dim3 grid{1, 1, 1}, block{1, 1, 1};
  uint32_t shared;
  alignas(16) unsigned char bytes[1];
};
struct Kernels {
  std::mutex mutex;
  std::map<Function, const Kernel*> of;
};
Kernels& kernels() {
  static Kernels* const all = new Kernels;
  return *all;
}
template <class T>
void give(unsigned char* result, T v) {
  if (result) memcpy(result, &v, sizeof v);
}
void* pointer(const unsigned char* parameter) { return reinterpret_cast<void*>(uintptr_t(argument<uint64_t>(parameter))); }
}  // namespace

uint64_t current_graph() { return uint64_t(uintptr_t(rt::running_graph())); }
void system_cudaGraphLaunch(unsigned char* result, unsigned char* const* parameter) {
  give(result, int32_t(cudaGraphLaunch(static_cast<cudaGraphExec_t>(pointer(parameter[0])), static_cast<cudaStream_t>(pointer(parameter[1])))));
}
void system_cudaGraphKernelNodeUpdatesApply(unsigned char* result, unsigned char* const* parameter) {
  give(result, int32_t(rt::update_nodes(static_cast<const cudaGraphKernelNodeUpdate*>(pointer(parameter[0])), argument<uint64_t>(parameter[1]))));
}
void system_cudaGraphKernelNodeSetParam(unsigned char* result, unsigned char* const* parameter) {
  cudaGraphKernelNodeUpdate u{static_cast<cudaGraphDeviceNode_t>(pointer(parameter[0])), cudaGraphKernelNodeFieldParam, {dim3()}};
  u.updateData.param.offset = argument<uint64_t>(parameter[1]), u.updateData.param.pValue = pointer(parameter[2]), u.updateData.param.size = argument<uint64_t>(parameter[3]);
  give(result, int32_t(rt::update_nodes(&u, 1)));
}
void system_cudaGraphKernelNodeSetEnabled(unsigned char* result, unsigned char* const* parameter) {
  cudaGraphKernelNodeUpdate u{static_cast<cudaGraphDeviceNode_t>(pointer(parameter[0])), cudaGraphKernelNodeFieldEnabled, {dim3()}};
  u.updateData.isEnabled = *parameter[1];
  give(result, int32_t(rt::update_nodes(&u, 1)));
}
void system_cudaGraphKernelNodeSetGridDim(unsigned char* result, unsigned char* const* parameter) {
  uint32_t grid[3];
  memcpy(grid, parameter[1], 12);
  const cudaGraphKernelNodeUpdate u{static_cast<cudaGraphDeviceNode_t>(pointer(parameter[0])), cudaGraphKernelNodeFieldGridDim, {dim3(grid[0], grid[1], grid[2])}};
  give(result, int32_t(rt::update_nodes(&u, 1)));
}

void system_cudaCDP2GetParameterBufferV2(unsigned char* result, unsigned char* const* parameter) {
  const Kernel* kernel;
  {
    const std::lock_guard<std::mutex> lock(kernels().mutex);
    const auto k = kernels().of.find(reinterpret_cast<Function>(uintptr_t(argument<uint64_t>(parameter[0]))));
    if (k == kernels().of.end()) stop("a launch from inside a kernel of a function that is no kernel");
    kernel = k->second;
  }
  auto* const p = new (malloc(sizeof(Prepared) + kernel->bytes)) Prepared;
  p->kernel = kernel, p->shared = argument<uint32_t>(parameter[3]);
  memcpy(&p->grid, parameter[1], 12), memcpy(&p->block, parameter[2], 12);
  give(result, uint64_t(uintptr_t(p->bytes)));
}
void system_cudaCDP2LaunchDeviceV2(unsigned char* result, unsigned char* const* parameter) {
  auto* const p = reinterpret_cast<Prepared*>(static_cast<unsigned char*>(pointer(parameter[0])) - offsetof(Prepared, bytes));
  const std::shared_ptr<Prepared> kept(p, free);
  auto places = std::make_shared<std::vector<unsigned char*>>();
  for (const uint32_t* at = p->kernel->places; *at != ~0u; at++) places->push_back(p->bytes + *at);
  const size_t bytes = p->shared ? size_t(p->kernel->dynamic) + p->shared : p->kernel->fixed;
  give(result, rt::device_error(device_launch(p->grid, p->block, bytes, static_cast<cudaStream_t>(pointer(parameter[1])), [kept, places] {
    workspace = nullptr, plain_shared = !device_shared();
    kept->kernel->run(nullptr, places->data());
  })));
}
/* The kernel that a pointer in a kernel means */
static const Kernel* kernel_at(const void* function) {
  const std::lock_guard<std::mutex> lock(kernels().mutex);
  const auto k = kernels().of.find(reinterpret_cast<Function>(const_cast<void*>(function)));
  return k == kernels().of.end() ? nullptr : k->second;
}
static cudaError_t attributes_of(cudaFuncAttributes* to, const void* function) {
  const Kernel* const kernel = kernel_at(function);
  if (!to || !kernel) return rt::device_error(cudaErrorInvalidValue);
  const cudaError_t e = cudaFuncGetAttributes(to, function);
  to->sharedSizeBytes = kernel->fixed;
  return e;
}
static cudaError_t blocks_of(int* to, const void* function, int threads, size_t bytes, unsigned) {
  const Kernel* const kernel = kernel_at(function);
  if (!to || !kernel) stop("cudaOccupancyMaxActiveBlocksPerMultiprocessor in a kernel without a place for the answer or without a kernel: a fault on a GB10");
  *to = occupancy::active(function, threads, bytes, kernel->fixed);
  return threads < 1 ? cudaErrorInvalidValue : cudaSuccess;
}
static cudaError_t blocks_of_any(int* to, const void* function, int threads, size_t bytes) { return blocks_of(to, function, threads, bytes, 0); }

/* A function of the runtime with the parameters of a call: the bytes of each are at its place */
template <auto F>
struct Call;
template <class R, class... P, R (*F)(P...)>
struct Call<F> {
  template <size_t... I>
  static void run(unsigned char* result, unsigned char* const* parameter, std::index_sequence<I...>) {
    if constexpr (std::is_pointer_v<R>) give(result, uint64_t(uintptr_t(F(argument<P>(parameter[I])...))));
    else give(result, int32_t(F(argument<P>(parameter[I])...)));
  }
  static void run(unsigned char* result, unsigned char* const* parameter) { run(result, parameter, std::index_sequence_for<P...>{}); }
};
#define CUDA_EMU_DEFINE(name, function) \
  void system_cudaCDP2##name(unsigned char* result, unsigned char* const* parameter) { Call<&function>::run(result, parameter); }
CUDA_EMU_DEVICE_FUNCTIONS(CUDA_EMU_DEFINE)
#undef CUDA_EMU_DEFINE

void add(const Image* image) {
  {
    const std::lock_guard<std::mutex> lock(kernels().mutex);
    for (const Kernel* k = image->kernels; k->name; k++) kernels().of[k->run] = k;
  }
  if (in_dlopen) images().fresh = image;
  else images().linked.push_back(image);
}
}  // namespace ptx_module

long rt::shared_of_module(const ModuleLaunch& launch) {
  const ptx_module::Image* const image = ptx_module::image_of(launch);
  for (const ptx_module::Kernel* k = image ? image->kernels : nullptr; k && k->name; k++)
    if (!strcmp(k->name, launch.kernel)) return k->fixed;
  return -1;
}

bool rt::cluster_of_module(const ModuleLaunch& launch, unsigned cluster[3]) {
  const ptx_module::Image* const image = ptx_module::image_of(launch);
  for (const ptx_module::Kernel* k = image ? image->kernels : nullptr; k && k->name; k++)
    if (!strcmp(k->name, launch.kernel)) return std::copy_n(k->cluster, 3, cluster), k->cluster[0] != 0;
  return false;
}

CUresult rt::run_module(const ModuleLaunch& launch) {
  const ptx_module::Image* const image = ptx_module::image_of(launch);
  if (!image) return CUDA_ERROR_NOT_SUPPORTED;
  const ptx_module::Kernel* kernel = image->kernels;
  while (kernel->name && strcmp(kernel->name, launch.kernel)) kernel++;
  if (!kernel->name) return CUDA_ERROR_NOT_FOUND;
  const size_t bytes = launch.shared ? size_t(kernel->dynamic) + launch.shared : kernel->fixed;
  if (bytes > 101376u) return CUDA_ERROR_INVALID_VALUE;
  LaunchWith with;
  with.cooperative = launch.cooperative, with.clusters = launch.cluster[0] != 0, with.cluster = dim3(launch.cluster[0], launch.cluster[1], launch.cluster[2]);
  with.preferred = dim3(launch.preferred[0], launch.preferred[1], launch.preferred[2]);
  if (kernel->cluster[0]) {
    const uint32_t* const own = kernel->cluster;
    if (with.clusters && (own[0] != launch.cluster[0] || own[1] != launch.cluster[1] || own[2] != launch.cluster[2])) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
    if (launch.grid[0] % own[0] || launch.grid[1] % own[1] || launch.grid[2] % own[2]) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
    with.clusters = true, with.cluster = dim3(own[0], own[1], own[2]);
  }
  const dim3 grid(launch.grid[0], launch.grid[1], launch.grid[2]), block(launch.block[0], launch.block[1], launch.block[2]);
  ptx_module::Workspace space;
  auto* const parameters = reinterpret_cast<unsigned char* const*>(launch.parameters);
  const auto body = [run = kernel->run, parameters, at = launch.cooperative ? &space : nullptr, plain = !with.clusters && !device_shared(), graph = rt::graph_run] {
    rt::graph_run = graph;
    ptx_module::workspace = at, ptx_module::plain_shared = plain;
    run(nullptr, parameters);
  };
  run_blocks(grid, block, bytes, with, launch.non_portable, body);
  return CUDA_SUCCESS;
}
}  // namespace emu

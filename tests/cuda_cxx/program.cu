// SPDX-License-Identifier: Apache-2.0
// CUDA's C++ runtime: devices, streams, events, launches of functors and functions with their hierarchies and options, buffers and copies. The same source for nvcc on a GB10 and for the emulator.
// Each case prints a line: values, or a digest of what a kernel wrote. README.md has the commands
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda/work_stealing>

#include <vector>

#include "lines.h"

struct Ranks {  // what each thread knows of its place, by the configuration
  template <class Config> __device__ void operator()(const Config& config, int* out) const {
    int* const o = out + 12 * cuda::gpu_thread.rank_as<int>(cuda::grid, config);
    const auto in_block = cuda::gpu_thread.index(cuda::block, config); const auto in_grid = cuda::block.index(cuda::grid, config);
    o[0] = in_block.x, o[1] = in_block.y, o[2] = in_block.z, o[3] = in_grid.x, o[4] = in_grid.y, o[5] = in_grid.z;
    o[6] = cuda::gpu_thread.rank_as<int>(cuda::block, config), o[7] = cuda::block.rank_as<int>(cuda::grid, config);
    o[8] = cuda::gpu_thread.count_as<int>(cuda::block, config), o[9] = cuda::gpu_thread.count_as<int>(cuda::grid, config), o[10] = cuda::block.count_as<int>(cuda::grid, config);
    o[11] = threadIdx.x + 1000 * blockIdx.x;
  }
};
struct Plain { int factor; __device__ void operator()(int* out, int add) { factor += 1; out[blockIdx.x * blockDim.x + threadIdx.x] = factor * int(threadIdx.x) + add; } };
struct Shared {  // dynamic shared memory by the configuration
  template <class Config> __device__ void operator()(const Config& config, int* out) const {
    auto box = cuda::dynamic_shared_memory(config);
    const int t = threadIdx.x, n = int(box.size());
    for (int i = t; i < n; i += blockDim.x) box[i] = i * i + blockIdx.x;
    __syncthreads();
    int sum = 0; for (int i = (t * 37) % blockDim.x; i < n; i += blockDim.x) sum += box[n - 1 - i];
    out[blockIdx.x * blockDim.x + t] = sum;
  }
};
struct Meet {  // all blocks of the grid at once: each waits until all the threads have come, twice
  __device__ static void wait(int* count, int all) { atomicAdd(count, 1); while (atomicAdd(count, 0) < all) __nanosleep(100); }
  __device__ void operator()(int* out, int* count) const {
    const int me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
    atomicExch(out + me, me * 3); wait(count, all);
    const int other = atomicAdd(out + (me + 200) % all, 0); wait(count + 1, all); atomicExch(out + me, other + 1);
  }
};
struct Clusters {
  template <class Config> __device__ void operator()(const Config& config, int* out) const {
    const int me = blockIdx.x * blockDim.x + threadIdx.x;
    out[me] = cuda::block.rank_as<int>(cuda::cluster, config) + 10 * cuda::cluster.rank_as<int>(cuda::grid, config) + 100 * cuda::block.count_as<int>(cuda::cluster, config) + 1000 * __clusterRelativeBlockRank();
  }
};
struct WithDefaults {  // a kernel that brings a part of its configuration
  __host__ __device__ auto default_config() const { return cuda::make_config(cuda::block_dims<32>()); }
  template <class Config> __device__ void operator()(const Config& config, int* out) const { out[cuda::gpu_thread.rank_as<int>(cuda::grid, config)] = cuda::gpu_thread.count_as<int>(cuda::block, config); }
};
template <class Config> __global__ void function(Config config, int* out, short add) { out[cuda::gpu_thread.rank_as<int>(cuda::grid, config)] = add * int(cuda::gpu_thread.rank_as<int>(cuda::block, config)); }
__global__ void without(int* out, float x) { out[blockIdx.x * blockDim.x + threadIdx.x] = __float_as_int(x * (threadIdx.x + 1)); }

template <int Rank> struct Stealing {  // a block takes the work of blocks that have not started. libcu++ gives 1 for an index that is not asked for
  __device__ void operator()(int* out) const {
    const int t = threadIdx.x, width = gridDim.x, height = gridDim.y;
    cuda::device::for_each_canceled_block<Rank>([=](dim3 b) {
      const int at = b.x + width * ((Rank > 1 ? b.y : 0) + height * (Rank > 2 ? b.z : 0));
      atomicAdd(out + at * 32 + t, int(b.x * 100 + b.y * 10000 + b.z * 1000000) + t);
    });
  }
};

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // the lines before a stop are out
  const cuda::device_ref device = cuda::devices[0]; namespace at = cuda::device_attributes;
  printf("devices %d, first %d\n", int(cuda::devices.size()), device.get());
  printf("sm %d.%d, threads %d, warp %d, processors %d\n", device.attribute(at::compute_capability_major), device.attribute(at::compute_capability_minor), device.attribute(at::max_threads_per_block), device.attribute(at::warp_size), device.attribute(at::multiprocessor_count));
  printf("block %d %d %d, grid %d %d %d\n", device.attribute(at::max_block_dim_x), device.attribute(at::max_block_dim_y), device.attribute(at::max_block_dim_z), device.attribute(at::max_grid_dim_x), device.attribute(at::max_grid_dim_y), device.attribute(at::max_grid_dim_z));
  printf("shared %d, managed %d, pageable %d, streams with priorities %d\n", device.attribute(at::max_shared_memory_per_block), int(device.attribute(at::managed_memory)), int(device.attribute(at::pageable_memory_access)), int(device.attribute(at::stream_priorities_supported)));

  cuda::stream stream{device}; cuda::stream second{device, -1};
  printf("priorities %d %d, another stream %d, the same %d\n", stream.priority(), second.priority(), int(stream != second), int(stream == cuda::stream_ref{stream.get()}));

  { Out o(stream, 12 * 4 * 2 * 3 * 2 * 3 * 2); cuda::launch(stream, cuda::make_config(cuda::make_hierarchy(cuda::block_dims(dim3(4, 2, 3)), cuda::grid_dims(dim3(2, 3, 2)))), Ranks{}, o.p); o.print("ranks"); }
  { Out o(stream, 12 * 64 * 5); cuda::launch(stream, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims<5>()), Ranks{}, o.p); o.print("ranks of constants"); }
  { Out o(stream, 96 * 3); const Plain k{4}; cuda::launch(stream, cuda::make_config(cuda::block_dims(96), cuda::grid_dims(3)), k, o.p, 7); o.print("a functor of its own"); printf("the caller's %d\n", k.factor); }
  { Out o(stream, 128 * 2); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(2), cuda::dynamic_shared_memory<int[]>(1000)), Shared{}, o.p); o.print("shared memory"); }
  { Out o(stream, 128 * 2); cuda::launch(second, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(2), cuda::dynamic_shared_memory<int[]>(20000, cuda::non_portable), cuda::launch_priority(-1)), Shared{}, o.p); second.sync(); o.print("much shared memory"); }
  { Out o(stream, 64 * 6), count(stream, 2); cudaMemset(count.p, 0, 8); cuda::launch(stream, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims(6), cuda::cooperative_launch{}), Meet{}, o.p, count.p); o.print("a cooperative launch"); }
  { Out o(stream, 32 * 8); cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::cluster_dims<2>(), cuda::grid_dims(4)), Clusters{}, o.p); o.print("clusters"); }
  { Out o(stream, 32 * 4); cuda::launch(stream, cuda::make_config(cuda::grid_dims(4)), WithDefaults{}, o.p); o.print("a block of the kernel's"); }
  { Out o(stream, 40 * 3); const auto config = cuda::make_config(cuda::block_dims(40), cuda::grid_dims(3)); cuda::launch(stream, config, function<cuda::std::remove_const_t<decltype(config)>>, o.p, 5); o.print("a function with it"); }
  { Out o(stream, 40 * 3); cuda::launch(stream, cuda::make_config(cuda::block_dims(40), cuda::grid_dims(3)), without, o.p, 1.5f); o.print("a function without it"); }
  { Out o(stream, 32 * 300); cudaMemset(o.p, 0, o.n * 4); cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(300)), Stealing<1>{}, o.p); o.print("taken work"); }
  { Out o(stream, 32 * 300); cudaMemset(o.p, 0, o.n * 4); cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(dim3(60, 5))), Stealing<2>{}, o.p); o.print("taken work of a plane"); }
  { Out o(stream, 32 * 300); cudaMemset(o.p, 0, o.n * 4); cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(dim3(10, 5, 6))), Stealing<3>{}, o.p); o.print("taken work of a volume"); }

  expect("too much shared memory", [&] { Out o(stream, 256); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(2), cuda::dynamic_shared_memory<int[]>(20000)), Shared{}, o.p); });
  expect("more than a device has", [&] { Out o(stream, 256); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(2), cuda::dynamic_shared_memory<int[]>(30000, cuda::non_portable)), Shared{}, o.p); });
  expect("no blocks", [&] { Out o(stream, 256); cuda::launch(stream, cuda::make_config(cuda::block_dims(32), cuda::grid_dims(0)), Plain{1}, o.p, 1); });
  expect("a block that is too large", [&] { Out o(stream, 256); cuda::launch(stream, cuda::make_config(cuda::block_dims(2048), cuda::grid_dims(1)), Plain{1}, o.p, 1); });

  const auto event = stream.record_event(); second.wait(event); second.wait(stream); event.sync(); second.sync();
  printf("done %d %d %d\n", int(event.is_done()), int(stream.is_done()), int(second.is_done()));

  auto& pool = cuda::device_default_memory_pool(device);
  auto numbers = cuda::make_buffer<int>(stream, pool, 1000, 42); auto more = cuda::make_buffer<int>(stream, pool, 1000, cuda::no_init);
  cuda::launch(stream, cuda::make_config(cuda::block_dims(100), cuda::grid_dims(5)), Plain{2}, numbers.data() + 250, 3);
  cuda::copy_bytes(stream, numbers, more); std::vector<int> host(1000, 1); cuda::copy_bytes(stream, more, host); stream.sync(); line("a buffer", host);
  cuda::fill_bytes(stream, numbers, uint8_t(0xA7)); cuda::copy_bytes(stream, numbers, host); stream.sync(); line("filled", host);
  cuda::mr::legacy_pinned_memory_resource pinned_memory;
  auto pinned = cuda::make_buffer<int>(stream, pinned_memory, 500, 9); stream.sync(); int sum = 0; for (int x : pinned) sum += x; printf("pinned %d of %d\n", sum, int(pinned.size()));
  auto listed = cuda::make_buffer<int>(stream, pool, {5, -6, 7}); auto copied = cuda::make_buffer(stream, pinned_memory, listed); stream.sync(); printf("listed %d %d %d\n", copied.begin()[0], copied.begin()[1], copied.begin()[2]);
  { cuda::shared_device_memory_pool own{device}; auto x = cuda::make_buffer<int>(stream, own, 64, 3); std::vector<int> back(64); cuda::copy_bytes(stream, x, back); stream.sync(); line("a pool of its own", back); }

  std::vector<int> order; const cuda::timed_event before{stream};
  cuda::host_launch(stream, [&](int x) { order.push_back(x); }, 1); cuda::host_launch(stream, [&] { order.push_back(int(order.size()) + 10); }); const cuda::timed_event after{stream}; stream.sync();
  printf("the host's %d %d, time went %d\n", order.at(0), order.at(1), int((after - before).count() >= 0));
}

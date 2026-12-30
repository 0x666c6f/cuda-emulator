// SPDX-License-Identifier: Apache-2.0
// Launches by cuda::launch that the emulator refuses
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>

#include <string>

struct Nothing { __device__ void operator()() const {} };

int main(int, char** argv) {
  const std::string mode = argv[1]; cuda::stream stream{cuda::devices[0]};
  if (mode == "ok") cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(256), cuda::cooperative_launch{}, cuda::dynamic_shared_memory<char[]>(30000)), Nothing{});
  if (mode == "blocks") cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(257), cuda::cooperative_launch{}), Nothing{});
  if (mode == "clusters") cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::cluster_dims<2>(), cuda::grid_dims(4), cuda::cooperative_launch{}), Nothing{});
}

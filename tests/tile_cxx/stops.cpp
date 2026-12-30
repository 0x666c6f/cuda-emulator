// SPDX-License-Identifier: Apache-2.0
// What CUDA leaves open stops with a message. stops NUMBER
#include <cuda_builtins.h>
#include <cuda_tile.h>
#include <cstdio>
#include <cstdlib>
namespace ct = cuda::tiles;
int main(int, char** argv) {
  alignas(128) static unsigned char region[4096];
  alignas(8) static int data[64];
  emu::shared_region(region, sizeof region);
  emu::run_tiles(1, [&] {
    using T = ct::tile<int, ct::shape<8>>;
    const auto view = ct::partition_view(ct::tensor_span(data, ct::extents(20u)), ct::shape<8>{});
    const T x = view.load(1), zero = ct::zeros<T>();
    switch (atoi(argv[1])) {
      case 0: view.store(view.load_masked(2) + x, 0); view.store_masked(x, 2); break;
      case 1: view.load(2); break;
      case 2: view.store(x, 2); break;
      case 3: view.store(x / zero, 0); break;
      case 4: view.store(x % zero, 0); break;
      case 5: view.store(x << 32, 0); break;
      case 6: view.store(x >> -1, 0); break;
      case 7: ct::partition_view(ct::tensor_span((int*)((char*)data + 2), ct::extents(20u)), ct::shape<8>{}).load(0); break;
      case 8: ct::partition_view(ct::tensor_span((int*)nullptr, ct::extents(20u)), ct::shape<8>{}).load(0); break;
      case 9: ct::extract(x, ct::shape<4>{}, 2); break;
      case 10: view.load(-1); break;
    }
  });
  if (atoi(argv[1]) == 0)  // far more than the stack of a kernel
    emu::run_tiles(1, [&] {
      using Big = ct::tile<double, ct::shape<512, 256>>;
      const Big x = ct::element_cast<double>(ct::iota<ct::tile<int, ct::shape<512, 256>>>()), y = ct::full<Big>(2);
      Big z = x + y;
      z = x * y - z;
      auto last = ct::extract(ct::transpose(z), ct::shape<1, 1>{}, 255, 511);
      if (double(last) != 131071. - 2) abort();
    });
  puts("done");
}

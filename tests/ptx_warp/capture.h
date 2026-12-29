// SPDX-License-Identifier: Apache-2.0

template <class T>
static void save(const char* name, const std::vector<T>& v) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(v.data(), sizeof(T), v.size(), f) != v.size() || fclose(f)) std::exit(2);
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(3);
  }
}
#endif

static void run(const std::vector<Inputs>& src, std::vector<Results>& dst) {
  constexpr U threads = 128;
  const dim3 shape(stride / threads / 32, 8, 4);
  static_assert(stride % (32 * threads) == 0 && rows % stride == 0);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) std::exit(4);
  Inputs* a;
  Results* b;
  check(cudaMalloc(&a, rows * sizeof(Inputs)));
  check(cudaMalloc(&b, rows * sizeof(Results)));
  check(cudaMemcpy(a, src.data(), rows * sizeof(Inputs), cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, rows * sizeof(Results)));
  sweep<<<shape, threads>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(dst.data(), b, rows * sizeof(Results), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  memset(dst.data(), 0xa5, rows * sizeof(Results));
  emu::run_grid(shape, threads, 0, [&] { sweep(src.data(), dst.data()); });
#endif
  printf("%zu bytes for %u lanes\n", dst.size() * sizeof(Results), rows);
}

// SPDX-License-Identifier: Apache-2.0
template <class T>
static void save(const char* name, const char* suffix, const std::vector<T>& data) {
  char path[80];
  if (snprintf(path, sizeof(path), "%s.%s", name, suffix) >= int(sizeof(path))) std::exit(2);
  FILE* f = fopen(path, "wb");
  if (!f || fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || fclose(f)) std::exit(2);
}

static void save(const char* name, const std::vector<Input>& inputs, const std::vector<Output>& outputs) {
  save(name, "in", inputs);
  save(name, "out", outputs);
  printf("%s: %zu records, %zu output bytes\n", name, inputs.size(), outputs.size() * sizeof(Output));
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(3);
  }
}
#endif

static void run(const Input* src, Output* dst, U rows, U count, U threads, size_t sm = 0) {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) std::exit(4);
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  Input* a;
  Output* b;
  check(cudaMalloc(&a, size_t(rows) * sizeof(Input)));
  check(cudaMalloc(&b, size_t(rows) * sizeof(Output)));
  check(cudaMemcpy(a, src, size_t(rows) * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, size_t(rows) * sizeof(Output)));
  sweep<<<count, threads, sm>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(dst, b, size_t(rows) * sizeof(Output), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
#ifndef COPY_STORAGE
  alignas(128) static thread_local U storage[32768];
#endif
  emu::shared_region(storage, sizeof(storage));
  memset(dst, 0xa5, size_t(rows) * sizeof(Output));
  emu::run_grid(count, threads, sm, [&] { sweep(src, dst); });
#endif
}

// SPDX-License-Identifier: Apache-2.0
// What the programs of this folder print, and the memory that their kernels write
#pragma once
#include <cuda/stream>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

template <class V> void line(const char* name, const V& v) {
  uint64_t h = 14695981039346656037u;
  for (size_t i = 0; i < v.size() * sizeof(v[0]); i++) h = (h ^ ((const unsigned char*)v.data())[i]) * 1099511628211u;
  printf("%s %016llx\n", name, (unsigned long long)h);
}
struct Out {  // device memory for the results of one launch
  cuda::stream_ref stream; int* p; size_t n;
  Out(cuda::stream_ref s, size_t n_) : stream(s), n(n_) { cudaMalloc(&p, n * 4); cudaMemset(p, 0xC3, n * 4); }
  ~Out() { cudaFree(p); }
  void print(const char* name) { stream.sync(); std::vector<int> v(n); cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost); line(name, v); }
};
template <class F> void expect(const char* name, F f) {
  try { f(); printf("%s: no error\n", name); } catch (const cuda::cuda_error& e) { printf("%s: error %d\n", name, int(e.status())); }
  catch (const std::invalid_argument& e) { printf("%s: %s\n", name, e.what()); }
}

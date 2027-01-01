// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>

#include "project.h"

template <class T>
struct Array {  // memory of the device that goes back by itself
  T* at = nullptr;
  size_t n;
  explicit Array(size_t n) : n(n) { cudaMalloc(&at, n * sizeof(T)); cudaMemset(at, 0, n * sizeof(T)); }
  explicit Array(const std::vector<T>& v) : Array(v.size()) { cudaMemcpy(at, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
  ~Array() { cudaFree(at); }
  std::vector<T> host() const { std::vector<T> v(n); cudaMemcpy(v.data(), at, n * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};

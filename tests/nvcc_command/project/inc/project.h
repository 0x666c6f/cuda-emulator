// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

void kernels(), limits(), histogram(), numbers();

inline uint64_t digest(const void* data, size_t bytes) {  // FNV-1a
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; i++) h = (h ^ static_cast<const unsigned char*>(data)[i]) * 1099511628211ull;
  return h;
}
template <class T>
void line(const char* what, const std::vector<T>& v, int error) {
  printf("%s: %016llx, error %d\n", what, static_cast<unsigned long long>(digest(v.data(), v.size() * sizeof(T))), error);
}

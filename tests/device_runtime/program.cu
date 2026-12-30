// SPDX-License-Identifier: Apache-2.0
// kernels.h, launched by the runtime
#include <cstdio>

#include "host.h"
#include "kernels.h"

Record* record;
char* room;
int failed;

void launch(const char* kernel, int part) {
  if (!strcmp(kernel, "device")) device<<<1, 1>>>(record, part);
  if (!strcmp(kernel, "functions")) functions<<<1, 1>>>(record, part);
  if (!strcmp(kernel, "heap")) heap<<<1, 1>>>(record, part);
  if (!strcmp(kernel, "work")) work<<<1, 1>>>(record, room, part);
  failed = cudaGetLastError();
  if (!failed) failed = cudaDeviceSynchronize();
  if (!failed) failed = cudaGetLastError();
}

int main(int count, char** given) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  cudaMallocManaged(&record, sizeof *record);
  cudaMalloc(&room, ROOM);
  const Host host{record, launch, [] { return failed; }, [](const unsigned char* from) { cudaMemcpy(room, from, ROOM, cudaMemcpyHostToDevice); }, [](unsigned char* to) { cudaMemcpy(to, room, ROOM, cudaMemcpyDeviceToHost); }};
  run_all(host, count > 1 ? atoi(given[1]) : -1);
}

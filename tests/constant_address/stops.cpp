// SPDX-License-Identifier: Apache-2.0
// Wrong uses of the addresses of constant memory and __grid_constant__ parameters. None was run on a device, as CUDA does not say what one does.
#include "../atomics_fence/cases.h"

alignas(128) thread_local unsigned char region[8192];
__constant__ int two[2] = {1, 2};
__constant__ double wide = 3;
int plain;
volatile size_t sink;
struct Three { int x[3]; };
__global__ void kernel(const int first, const Three __grid_constant__ p, void (*use)(const int*, const Three&)) { use(&first, p); }
__global__ void other(const int first, void (*use)(const int*)) { use(&first); }
const Three* kept;

int main() {
  emu::shared_region(region, sizeof region);
  const auto with = [](const char* name, const char* error, void (*use)(const int*, const Three&)) { one(name, error, [=] { emu::run_grid(1, 32, 0, [=] { kernel(4, {{5, 6, 7}}, use); }); }); };
  const char kTo[] = "__cvta_generic_to_constant of an address in no __constant__ variable", kFrom[] = "__cvta_constant_to_generic of a number that is no place";
  const char kGrid[] = "__cvta_generic_to_grid_constant of an address in no __grid_constant__ parameter", kBack[] = "__cvta_grid_constant_to_generic of a number that is no place";
  with("a variable that is not marked", kTo, [](const int*, const Three&) { sink = __cvta_generic_to_constant(&plain); });
  with("a parameter for a constant", kTo, [](const int*, const Three& p) { sink = __cvta_generic_to_constant(&p); });
  with("the end of a variable", nullptr, [](const int*, const Three&) { if (__cvta_generic_to_constant(two + 2) != 8 || __cvta_constant_to_generic(16) != &wide + 1) emu::stop("another place"); });
  with("behind the last one", kFrom, [](const int*, const Three&) { sink = size_t(__cvta_constant_to_generic(17)); });
  with("the pointer for the number", kFrom, [](const int*, const Three&) { sink = size_t(__cvta_constant_to_generic(size_t(&wide))); });
  with("a parameter that is not marked", kGrid, [](const int* first, const Three&) { sink = __cvta_generic_to_grid_constant(first); });
  with("a constant for a parameter", kGrid, [](const int*, const Three&) { sink = __cvta_generic_to_grid_constant(two); });
  with("the number of the first parameter", kBack, [](const int*, const Three&) { sink = size_t(__cvta_grid_constant_to_generic(0)); });
  with("a place in the marked one", nullptr, [](const int*, const Three& p) { if (__cvta_grid_constant_to_generic(8) != &p.x[1]) emu::stop("another place"); });
  with("a marked one for a local variable", "__cvta_generic_to_local of an address in a __grid_constant__ parameter", [](const int*, const Three& p) { sink = __cvta_generic_to_local(&p); });
  with("a constant for global memory", "__cvta_generic_to_global of an address in constant memory", [](const int*, const Three&) { sink = __cvta_generic_to_global(two); });
  with("and the way back", "__cvta_global_to_generic of an address in constant memory", [](const int*, const Three&) { sink = size_t(__cvta_global_to_generic(size_t(two))); });
  with("the parameter of another lane", nullptr, [](const int*, const Three& p) { if (!threadIdx.x) kept = &p; __syncthreads(); if (!__isGridConstant(kept) || __cvta_generic_to_grid_constant(&kept->x[1]) != 8) emu::stop("another answer"); __syncthreads(); });  // as on a GB10: see ../address_lanes
  one("a kernel without one, behind a kernel with one", kGrid, [] {
    emu::run_grid(1, 32, 0, [] { kernel(4, {{5, 6, 7}}, [](const int*, const Three& p) { sink = __cvta_generic_to_grid_constant(&p); }); });
    emu::run_grid(1, 32, 0, [] { other(4, [](const int* p) { if (__isGridConstant(p)) emu::stop("another answer"); sink = __cvta_generic_to_grid_constant(p); }); });
  });
  one("no lane", "a question about the parameters of a kernel outside a running lane", [] { sink = __isGridConstant(two); });
  return told();
}

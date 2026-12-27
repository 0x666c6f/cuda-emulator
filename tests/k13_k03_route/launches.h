/* launches.h: what every source file of this route does with a launch. A kernel that its file does not name in
 * ROUTE_KERNELS ends the process before its first thread; the others are logged and go to the adapter's launch. */
#ifndef K13_K03_ROUTE_LAUNCHES_H
#define K13_K03_ROUTE_LAUNCHES_H

#include <string>
#include <utility>

struct RouteLog {
  std::string text;       /* a line per launch: kernel, grid, threads, shared bytes, integer mma's run (in warps) */
  std::string kernels;    /* their names alone */
  uint64_t mma_lanes = 0; /* of all launches so far */
};
extern RouteLog route_log;

[[noreturn]] inline void route_refuse(const std::string& what) {
  static std::string message; /* emu::stop takes a pointer */
  message = "k13_k03_route: REFUSED: " + what + " after [" + route_log.kernels + "]";
  emu::stop(message.c_str());
}

/* k_linear_u4 keeps a line of scales, four groups of 32 columns, in shared memory for each warp. A lane that goes on to the
 * next line overwrites it, and nothing in the source makes it wait for the other lanes' reads (k03_linear.cu:291, 312).
 * The numbers then depend on the order in which the emulator runs a warp's lanes: no result. Only a launch in which every
 * warp needs one line runs. -DROUTE_ANY_RANGES leaves this out, for the check that it is needed. */
template <class P>
auto route_ranges(const std::string& name, const P& p, int) -> decltype(p.ksplit, void()) {
#ifndef ROUTE_ANY_RANGES
  const uint32_t groups = p.k / 32u;
  for (uint32_t c = 0; c < p.ksplit; c++)
    if ((c * groups / p.ksplit) / 4u != ((c + 1u) * groups / p.ksplit - 1u) / 4u) route_refuse(name + " with more than one line of scales for a warp");
#endif
}
template <class P>
void route_ranges(const std::string&, const P&, long) {}

/* `call` is the text of spk_launch's arguments: "rt, KERNEL, ...". Commas in <> belong to the kernel. */
template <class... K, class... A>
void route_launch(const char* kernels, void (*region)(), const char* call, SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  const char* at = strchr(call, ',') + 2;
  size_t n = 0;
  for (int depth = 0; at[n] && (depth || at[n] != ','); n++) depth += (at[n] == '<') - (at[n] == '>');
  const std::string name(at, n);
  if ((" " + std::string(kernels) + " ").find(" " + name + " ") == std::string::npos) route_refuse(name);
  (route_ranges(name, args, 0), ...);
  if (region) region();
  const uint64_t before = route_log.mma_lanes;
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
  const uint64_t lanes = route_log.mma_lanes - before;
  if (lanes % 32u) emu::stop("k13_k03_route: part of a warp ran an mma");
  char line[256];
  snprintf(line, sizeof line, " %u,%u,%u %u,%u,%u %zu %llu\n", grid.x, grid.y, grid.z, block.x, block.y, block.z, smem, (unsigned long long)(lanes / 32u));
  route_log.text += name + line;
  route_log.kernels += (route_log.kernels.empty() ? "" : " ") + name;
}

#endif

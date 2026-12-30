// SPDX-License-Identifier: Apache-2.0
// The parts of algorithms.cu with CUB's functions for the threads of a block (11) and of a warp (12). Each kernel writes all that it gets.
template <class T> struct Lines {  // `items` numbers of each thread, one operation after the other
  T* p; int at = 0;
  __device__ Lines(T* out, int per_thread) : p(out + per_thread * (blockIdx.x * blockDim.x + threadIdx.x)) {}
  template <class V, int N> __device__ void put(const V (&v)[N]) { for (int i = 0; i < N; i++) p[at++] = T(v[i]); }
  template <class V> __device__ void put(V v) { p[at++] = T(v); }
};
template <class T, int N> __device__ void take(T (&v)[N], const T* in, int step) { for (int i = 0; i < N; i++) v[i] = in[(step * 977 + N * (blockIdx.x * blockDim.x + threadIdx.x) + i) % 8192]; }
constexpr int kPut = 96;

template <class T, int Threads, int Items> __global__ void sort_block(const T* in, T* out) {
  Lines<T> o(out, kPut); T v[Items]; int w[Items];
  typedef cub::BlockRadixSort<T, Threads, Items, int> Radix; typedef cub::BlockRadixSort<T, Threads, Items> Keys; constexpr bool even = !(Threads & (Threads - 1));  // CUB merges in blocks of 2^n threads only
  typedef cub::BlockMergeSort<T, even ? Threads : 64, Items, int> Merge; typedef cub::BlockLoad<T, Threads, Items> Load;
  __shared__ union { typename Radix::TempStorage radix; typename Keys::TempStorage keys; typename Merge::TempStorage merge; typename Load::TempStorage load; } s;
  Load(s.load).Load(in + blockIdx.x * Threads * Items, v); __syncthreads();
  Keys(s.keys).Sort(v); o.put(v); __syncthreads();
  take(v, in, 1); Keys(s.keys).SortDescending(v, 3, 17); o.put(v); __syncthreads();
  take(v, in, 2); for (int i = 0; i < Items; i++) w[i] = threadIdx.x * Items + i;
  Radix(s.radix).SortBlockedToStriped(v, w); o.put(v); o.put(w); __syncthreads();
  take(v, in, 3); for (int i = 0; i < Items; i++) w[i] = threadIdx.x * Items + i;
  if constexpr (even) Merge(s.merge).StableSort(v, w, Less()); o.put(v); o.put(w);
}
template <class T, int Threads, int Items> __global__ void sum_block(const T* in, T* out) {
  Lines<T> o(out, kPut); T v[Items], r[Items], first, last; int f[Items], g[Items];
  typedef cub::BlockScan<T, Threads, cub::BLOCK_SCAN_RAKING> Raking; typedef cub::BlockScan<T, Threads, cub::BLOCK_SCAN_WARP_SCANS> Warps;
  typedef cub::BlockReduce<T, Threads, cub::BLOCK_REDUCE_RAKING> Reduce; typedef cub::BlockReduce<T, Threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS> ByWarps;
  typedef cub::BlockDiscontinuity<T, Threads> Heads; typedef cub::BlockAdjacentDifference<T, Threads> Differences; typedef cub::BlockShuffle<T, Threads> Shuffle;
  __shared__ union { typename Raking::TempStorage raking; typename Warps::TempStorage warps; typename Reduce::TempStorage reduce; typename ByWarps::TempStorage by_warps;
                     typename Heads::TempStorage heads; typename Differences::TempStorage differences; typename Shuffle::TempStorage shuffle; } s;
  T all = 0; take(v, in, 4);
  Raking(s.raking).InclusiveSum(v, r, all); o.put(r); o.put(all); __syncthreads();
  Warps(s.warps).ExclusiveSum(v, r); o.put(r); __syncthreads();
  Warps(s.warps).ExclusiveScan(v, r, T(3), cuda::maximum<>{}, all); o.put(r); o.put(all); __syncthreads();
  all = Reduce(s.reduce).Sum(v); o.put(threadIdx.x ? T(0) : all); __syncthreads();  // the result is that of thread 0
  all = ByWarps(s.by_warps).Reduce(v, cuda::minimum<>{}); o.put(threadIdx.x ? T(0) : all); __syncthreads();
  Heads(s.heads).FlagHeads(f, v, Far2()); o.put(f); __syncthreads();
  Heads(s.heads).FlagHeadsAndTails(f, g, v, Far2()); o.put(f); o.put(g); __syncthreads();
  Differences(s.differences).SubtractLeft(v, r, cuda::std::minus<>{}); o.put(r); __syncthreads();
  Differences(s.differences).SubtractRight(v, r, cuda::std::minus<>{}, T(9)); o.put(r); __syncthreads();
  first = last = v[0]; Shuffle(s.shuffle).Offset(v[0], first, 5); o.put(first); __syncthreads(); Shuffle(s.shuffle).Rotate(v[0], last, 40); o.put(last); __syncthreads();
  for (int i = 0; i < Items; i++) r[i] = T(1); Shuffle(s.shuffle).Up(v, r); if (!threadIdx.x) r[0] = T(1); o.put(r);
}
template <class T, int Threads, int Items> __global__ void move_block(const T* in, T* out) {
  Lines<T> o(out, kPut); T v[Items], r[Items]; int rank[Items];
  typedef cub::BlockExchange<T, Threads, Items> Exchange; typedef cub::BlockHistogram<unsigned char, Threads, Items, 32, cub::BLOCK_HISTO_SORT> Sorted; typedef cub::BlockHistogram<unsigned char, Threads, Items, 32, cub::BLOCK_HISTO_ATOMIC> Atomic;
  __shared__ union { typename Exchange::TempStorage exchange; typename Sorted::TempStorage sorted; typename Atomic::TempStorage atomic; } s; __shared__ unsigned count[32];
  take(v, in, 5); Exchange(s.exchange).BlockedToStriped(v, r); o.put(r); __syncthreads();
  Exchange(s.exchange).StripedToBlocked(v, r); o.put(r); __syncthreads();
  Exchange(s.exchange).BlockedToWarpStriped(v, r); o.put(r); __syncthreads();
  for (int i = 0; i < Items; i++) rank[i] = ((threadIdx.x * Items + i) * 7919) % (Threads * Items);
  Exchange(s.exchange).ScatterToBlocked(v, r, rank); o.put(r); __syncthreads();
  Exchange(s.exchange).ScatterToStriped(v, r, rank); o.put(r); __syncthreads();
  unsigned char c[Items]; for (int i = 0; i < Items; i++) c[i] = (unsigned char)(((const unsigned*)in)[(threadIdx.x * Items + i) % 8192] >> 7 & 31);
  Sorted(s.sorted).Histogram(c, count); __syncthreads(); o.put(threadIdx.x < 32 ? count[threadIdx.x] : 0); __syncthreads();
  Atomic(s.atomic).Histogram(c, count); __syncthreads(); o.put(threadIdx.x < 32 ? count[threadIdx.x] : 0);
}
// A warp, or a part of one whose size divides 32, as CUB asks for
template <class T, int Width> __global__ void warps_of(const T* in, T* out) {
  Lines<T> o(out, kPut); T v[4], r[4], x, y; const int group = threadIdx.x / Width, lane = threadIdx.x % Width;
  typedef cub::WarpScan<T, Width> Scan; typedef cub::WarpReduce<T, Width> Reduce;  typedef cub::WarpExchange<T, 4, Width> Exchange; typedef cub::WarpMergeSort<T, 4, Width> Merge;
  __shared__ typename Scan::TempStorage scan[128 / Width]; __shared__ typename Reduce::TempStorage reduce[128 / Width];
  __shared__ typename Exchange::TempStorage exchange[128 / Width]; __shared__ typename Merge::TempStorage merge[128 / Width];
  take(v, in, 6);
  Scan(scan[group]).InclusiveSum(v[0], x); o.put(x); Scan(scan[group]).ExclusiveSum(v[1], x); o.put(x);
  Scan(scan[group]).Scan(v[2], x, y, cuda::maximum<>{}); o.put(x); o.put(lane ? y : T(0));  // of the first lane there is none
  o.put(Scan(scan[group]).Broadcast(v[3], Width / 2));
  x = Reduce(reduce[group]).Sum(v[0]); o.put(lane ? T(0) : x); x = Reduce(reduce[group]).Max(v[1]); o.put(lane ? T(0) : x);
  const bool head = lane == 0 || lane % 5 == 3; x = Reduce(reduce[group]).HeadSegmentedSum(v[2], head); o.put(head ? x : T(0));
  const bool tail = lane == Width - 1 || lane % 3 == 1; y = Reduce(reduce[group]).TailSegmentedSum(v[3], tail); o.put(lane == 0 || (lane - 1) % 3 == 1 ? y : T(0));
  Exchange(exchange[group]).BlockedToStriped(v, r); o.put(r); Exchange(exchange[group]).StripedToBlocked(v, r); o.put(r);
  Merge(merge[group]).Sort(v, Less()); o.put(v);
}
template <class T> void of_blocks() {
  Random r{77}; Device<T> in(drawn<T>(r, 8192)); const std::string name = name_of<T>();
  const auto run = [&](const char* what, auto kernel, int blocks, int threads) { Device<T> o(kPut * blocks * threads); start(blocks, threads, kernel, in.p, o.p); line(std::string(what) + " " + name + " " + std::to_string(threads), o.host()); };
  run("sort", sort_block<T, 64, 4>, 4, 64); run("sort", sort_block<T, 96, 7>, 3, 96); run("sort", sort_block<T, 256, 1>, 2, 256);
  run("sum", sum_block<T, 64, 4>, 4, 64); run("sum", sum_block<T, 96, 7>, 3, 96); run("sum", sum_block<T, 20, 2>, 5, 20);
  run("move", move_block<T, 64, 4>, 4, 64); run("move", move_block<T, 128, 8>, 2, 128);
}
template <class T> void of_warps() {
  Random r{78}; Device<T> in(drawn<T>(r, 8192)); const std::string name = name_of<T>();
  const auto run = [&](const char* what, auto kernel) { Device<T> o(kPut * 3 * 128); start(3, 128, kernel, in.p, o.p); line(std::string(what) + " " + name, o.host()); };
  run("warps of 32", warps_of<T, 32>); run("warps of 16", warps_of<T, 16>); run("warps of 8", warps_of<T, 8>); run("warps of 4", warps_of<T, 4>);
}

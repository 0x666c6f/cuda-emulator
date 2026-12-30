// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <utility>

namespace cooperative_groups {
namespace details {
// Elect a compact group rank, not a physical lane number. Use the existing
// masked rendezvous for groups that use elect.sync on this CUDA target.
template <class G>
unsigned elect_rank(const G& group) {
  const unsigned in[] = {partition::mask(group), group.thread_rank()};
  return emu::warp_op(emu::reduce_warp<emu::Reduce::min_u32>, in, 2).out[0];
}

inline unsigned invoke_rank(const coalesced_group& group) { return elect_rank(group); }
template <unsigned N, class Parent>
unsigned invoke_rank(const thread_block_tile<N, Parent>& group) {
  static_assert(N <= 32, "group invocation requires a single-warp tile or a coalesced group");
  if constexpr (N == 32) return elect_rank(group);
  return 0;
}

template <class Fn, class... Args>
using invoke_value = std::remove_reference_t<decltype(
    std::declval<Fn>()(std::declval<Args>()...))>;

template <class G, class Fn, class... Args>
invoke_value<Fn, Args...> broadcast_result(const G& group, Fn&& fn, Args&&... args) {
  using Result = plain<invoke_value<Fn, Args...>>;
  static_assert(!std::is_void_v<Result>, "use invoke_one for a void callable");
  if constexpr (!std::is_void_v<Result>) {
    const unsigned source = invoke_rank(group);
    Result value{};
    if (group.thread_rank() == source)
      value = std::forward<Fn>(fn)(std::forward<Args>(args)...);
    return group.shfl(value, int(source));
  }
}
}  // namespace details

template <class Group, class Fn, class... Args>
void invoke_one(const Group& group, Fn&& fn, Args&&... args) {
  const unsigned source = details::invoke_rank(group);
  if (group.thread_rank() == source)
    std::forward<Fn>(fn)(std::forward<Args>(args)...);
}

template <class Fn, class... Args>
details::invoke_value<Fn, Args...> invoke_one_broadcast(const coalesced_group& group, Fn&& fn, Args&&... args) {
  return details::broadcast_result(group, std::forward<Fn>(fn), std::forward<Args>(args)...);
}

template <unsigned N, class Parent, class Fn, class... Args>
details::invoke_value<Fn, Args...> invoke_one_broadcast(const thread_block_tile<N, Parent>& group,
                                                       Fn&& fn, Args&&... args) {
  return details::broadcast_result(group, std::forward<Fn>(fn), std::forward<Args>(args)...);
}
}  // namespace cooperative_groups

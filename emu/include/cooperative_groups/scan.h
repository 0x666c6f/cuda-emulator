// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "details/operations.h"

namespace cooperative_groups {
template <class G, class T, class F>
auto inclusive_scan(const G& group, T&& value, F&& op) -> decltype(op(value, value)) {
  if constexpr (!details::supports_op<G>) {
    static_assert(details::supports_op<G>, "group scan requires a single-warp tile or a coalesced group");
  } else if constexpr (details::value_result<T, decltype(op(value, value))>()) {
    return details::prefix(group, value, op);
  } else {
    details::refuse_reference();
  }
}
template <class G, class T>
details::plain<T> inclusive_scan(const G& group, T&& value) {
  return inclusive_scan(group, std::forward<T>(value), plus<details::plain<T>>{});
}
template <class G, class T, class F>
auto exclusive_scan(const G& group, T&& value, F&& op) -> decltype(op(value, value)) {
  if constexpr (!details::supports_op<G>) {
    static_assert(details::supports_op<G>, "group scan requires a single-warp tile or a coalesced group");
  } else if constexpr (details::value_result<T, decltype(op(value, value))>()) {
    auto current = details::prefix(group, value, op);
    auto previous = group.shfl_up(current, 1);
    return group.thread_rank() ? previous : details::plain<T>{};
  } else {
    details::refuse_reference();
  }
}
template <class G, class T>
details::plain<T> exclusive_scan(const G& group, T&& value) {
  return exclusive_scan(group, std::forward<T>(value), plus<details::plain<T>>{});
}
}  // namespace cooperative_groups

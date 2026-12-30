// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cooperative_groups.h>

namespace cooperative_groups {
namespace details {
double add_double(double a, double b);
}  // namespace details

template <class T>
struct plus {
  T operator()(T a, T b) const {
    // CUDA integer addition wraps, including at the signed boundary.
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
      using U = std::make_unsigned_t<T>;
      return T(U(a) + U(b));
    } else if constexpr (std::is_same_v<T, float>) {
      return emu::add_rn(a, b);
    } else if constexpr (std::is_same_v<T, double>) {
      return details::add_double(a, b);
    } else {
      static_assert(!std::is_floating_point_v<T>, "group plus supports only float and double floating point");
      return a + b;
    }
  }
};
template <class T>
struct less {
  T operator()(T a, T b) const { return b < a ? b : a; }
};
template <class T>
struct greater {
  T operator()(T a, T b) const { return a < b ? b : a; }
};
template <class T>
struct bit_and {
  T operator()(T a, T b) const {
    static_assert(!std::is_floating_point_v<T>, "group bitwise operator cannot use floating-point values");
    return a & b;
  }
};
template <class T>
struct bit_or {
  T operator()(T a, T b) const {
    static_assert(!std::is_floating_point_v<T>, "group bitwise operator cannot use floating-point values");
    return a | b;
  }
};
template <class T>
struct bit_xor {
  T operator()(T a, T b) const {
    static_assert(!std::is_floating_point_v<T>, "group bitwise operator cannot use floating-point values");
    return a ^ b;
  }
};

namespace details {
template <class G>
inline constexpr bool supports_op = std::is_same_v<G, coalesced_group>;
template <unsigned N, class P>
inline constexpr bool supports_op<thread_block_tile<N, P>> = (N <= 32);

// CUDA compares types without cv/ref qualifiers. Its tile reduction
// returns a local accumulator, while coalesced reductions and both scans
// also instantiate a return from a temporary. Match the binding rules,
// but never return a dangling reference for the accepted forms.
template <class T, class R, bool TileReduction = false>
constexpr bool value_result() {
  static_assert(std::is_same_v<plain<T>, plain<R>>, "group operator must preserve value type");
  static_assert(!std::is_rvalue_reference_v<R>, "group result cannot bind an rvalue reference to an accumulator");
  static_assert(TileReduction || !std::is_lvalue_reference_v<R> || std::is_const_v<std::remove_reference_t<R>>,
                "group result cannot bind a mutable reference to a temporary");
  return std::is_same_v<plain<T>, plain<R>> && !std::is_reference_v<R>;
}

[[noreturn]] inline void refuse_reference() {
  emu::stop("group operator returns a dangling reference to a collective result");
}

template <class G, class T, class F>
T prefix(const G& group, T value, F& op) {
  static_assert(supports_op<G>, "group scan requires a single-warp tile or a coalesced group");
  for (unsigned stride = 1; stride < group.size(); stride *= 2) {
    T earlier = group.shfl_up(value, stride);
    if (group.thread_rank() >= stride) value = op(value, earlier);
  }
  return value;
}
}  // namespace details
}  // namespace cooperative_groups

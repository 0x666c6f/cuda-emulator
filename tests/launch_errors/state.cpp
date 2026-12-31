// SPDX-License-Identifier: Apache-2.0
// CPU invariants beyond the captured sequence. No reliance on assert in Release.
#include "validator.h"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace launch_validation;

static void require(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "launch validation: %s\n", what);
    std::exit(1);
  }
}

int main() {
  constexpr auto ok = Status::success;
  constexpr auto bad = Status::invalid_value;
  Kernel first, second;
  require(first.validate({0x7fffffffu, 65535, 65535}, {1, 16, 64}, 0) == ok, "inclusive grid and block limits");
  require(first.validate(1, {65536, 65536, 1}, 0) == bad, "wrapped product");
  require(first.validate(1, 1, std::numeric_limits<std::size_t>::max()) == bad, "truncated byte count");
  require(first.set_dynamic_limit(101376) == ok && first.set_dynamic_limit(101377) == bad &&
          first.set_dynamic_limit(-1) == bad && first.validate(1, 32, 101376) == ok &&
          first.validate(1, 32, 101377) == bad, "failed attribute writes must preserve the previous limit");
  require(second.validate(1, 32, 101376) == bad, "opt-in leaked to another kernel");

  Errors caller, other;
  unsigned calls = 0;
  auto body = [&] { ++calls; return ok; };
  require(caller.submit(bad, body) == bad && calls == 0, "rejected launch executed");
  require(caller.submit(ok, body) == ok && calls == 1, "accepted launch discarded");
  require(caller.peek() == bad && caller.peek() == bad && other.peek() == ok, "last error lost or leaked");
  require(caller.take() == bad && caller.peek() == ok && caller.synchronize() == ok,
          "immediate error survived take or became a completion error");

  // A deliberately failed operation proves synchronize observes a separate state.
  require(caller.submit(ok, [=] { return bad; }) == ok && caller.peek() == ok,
          "completion failure became an immediate validation error");
  require(caller.synchronize() == bad && caller.take() == bad && caller.synchronize() == ok,
          "completion failure was lost or replayed twice");
}

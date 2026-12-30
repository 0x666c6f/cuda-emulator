// SPDX-License-Identifier: Apache-2.0
// Focused regression fixture for exact logical distributed shared-memory bounds across
// all five pointer operations (__isCtaShared, __isClusterShared, __cluster_query_shared_rank,
// __cluster_map_shared_rank, __cluster_map_shared_multicast) when backing storage has padding.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr size_t kLogicalBytes = 256u;
constexpr size_t kBackingBytes = 8192u;  // 256 logical + 4096 guard + 3840 extra padding

alignas(128) thread_local uint8_t dyn_backing[kBackingBytes];
alignas(64) thread_local uint8_t static_buf[64];

void region() {
  emu::shared_region(dyn_backing, sizeof dyn_backing);
  (void)static_buf[0];
}

int cases = 0, failures = 0;

void check_abort(const char* label, const char* want_prefix, const std::function<void()>& fn) {
  ++cases;
  int pipefd[2];
  if (pipe(pipefd) != 0) _exit(2);
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) _exit(2);
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    fn();
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, size_t(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) _exit(2);
  const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  const std::string full = std::string("cuda_emu: ") + want_prefix;
  if (!aborted || err.rfind(full, 0) != 0) {
    ++failures;
    std::printf("WRONG %s: aborted=%d want=%s got=%s\n", label, int(aborted), want_prefix, err.c_str());
  }
}

void check_ok(const char* label, const std::function<void()>& fn) {
  ++cases;
  int pipefd[2];
  if (pipe(pipefd) != 0) _exit(2);
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) _exit(2);
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    fn();
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, size_t(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) _exit(2);
  const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0 && err.empty();
  if (!ok) {
    ++failures;
    std::printf("WRONG %s: status=0x%x stderr=%s\n", label, unsigned(status), err.c_str());
  }
}

void launch2(size_t smem_bytes, const std::function<void()>& body) {
  emu::blocks_together(4u, region);
  emu::run_grid(dim3(2, 1, 1), dim3(32, 1, 1), dim3(2, 1, 1), smem_bytes, body);
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "ASSERT FAIL: %s\n", msg);
    _exit(1);
  }
}
}  // namespace

int main() {
  region();
  const char kOutQuery[] = "__cluster_query_shared_rank of an address outside shared memory";
  const char kOutMap[] = "__cluster_map_shared_rank of an address outside shared memory";
  const char kOutMcast[] = "__cluster_map_shared_multicast of an address outside shared memory";

  // 1. Positive boundary: first (0) and last (kLogicalBytes - 1) valid bytes accepted by all 5 ops,
  //    both for own block and for peer block, while first byte past logical allocation (kLogicalBytes)
  //    reports false for __isCtaShared and __isClusterShared even though kBackingBytes == 8192.
  check_ok("own+peer valid boundaries [0, 255] accepted and byte 256 predicates false", [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) {
        dyn_backing[0] = uint8_t(0x10u + RANK);
        dyn_backing[kLogicalBytes - 1u] = uint8_t(0xA0u + RANK);
      }
      META;
      if (T == 0) {
        const uint32_t peer = RANK ^ 1u;
        for (size_t off : {size_t(0), kLogicalBytes - 1u}) {
          uint8_t* const own_p = dyn_backing + off;
          require(__isCtaShared(own_p) == 1u, "own valid byte __isCtaShared");
          require(__isClusterShared(own_p) == 1u, "own valid byte __isClusterShared");
          require(__cluster_query_shared_rank(own_p) == RANK, "own valid byte query rank");
          uint8_t* const peer_p = static_cast<uint8_t*>(__cluster_map_shared_rank(own_p, peer));
          require(__isCtaShared(peer_p) == 0u, "peer valid byte __isCtaShared");
          require(__isClusterShared(peer_p) == 1u, "peer valid byte __isClusterShared");
          require(__cluster_query_shared_rank(peer_p) == peer, "peer valid byte query rank");
          require(__cluster_map_shared_rank(peer_p, RANK) == own_p, "peer valid byte round-trip");
          const uint2 mc_own = __cluster_map_shared_multicast(own_p, 3u);
          require(emu::cluster_multicast_target(mc_own, peer) == peer_p, "own multicast target");
          const uint2 mc_peer = __cluster_map_shared_multicast(peer_p, 3u);
          require(emu::cluster_multicast_target(mc_peer, RANK) == own_p, "peer multicast target");
          const uint8_t want_byte = off == 0 ? uint8_t(0x10u + peer) : uint8_t(0xA0u + peer);
          require(*peer_p == want_byte, "peer valid byte value");
        }
        // First byte beyond logical allocation (offset == kLogicalBytes, inside 8192-byte padded backing).
        uint8_t* const own_past = dyn_backing + kLogicalBytes;
        require(__isCtaShared(own_past) == 0u, "own past-end byte reported CTA shared");
        require(__isClusterShared(own_past) == 0u, "own past-end byte reported cluster shared");
        uint8_t* const peer_base = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing, peer));
        uint8_t* const peer_past = peer_base + kLogicalBytes;
        require(__isCtaShared(peer_past) == 0u, "peer past-end byte reported CTA shared");
        require(__isClusterShared(peer_past) == 0u, "peer past-end byte reported cluster shared");
      }
      META;
    });
  });

  // 2. Own block: first byte beyond logical allocation (offset == kLogicalBytes) must be rejected by query/map/multicast.
  check_abort("own byte 256 rejected by __cluster_query_shared_rank", kOutQuery, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) (void)__cluster_query_shared_rank(dyn_backing + kLogicalBytes);
    });
  });
  check_abort("own byte 256 rejected by __cluster_map_shared_rank", kOutMap, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) (void)__cluster_map_shared_rank(dyn_backing + kLogicalBytes, RANK ^ 1u);
    });
  });
  check_abort("own byte 256 rejected by __cluster_map_shared_multicast", kOutMcast, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) (void)__cluster_map_shared_multicast(dyn_backing + kLogicalBytes, 3u);
    });
  });

  // 3. Peer block: first byte beyond peer's logical allocation (peer_base + kLogicalBytes) must be rejected by query/map/multicast.
  check_abort("peer byte 256 rejected by __cluster_query_shared_rank", kOutQuery, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) {
        uint8_t* const peer_base = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing, RANK ^ 1u));
        (void)__cluster_query_shared_rank(peer_base + kLogicalBytes);
      }
    });
  });
  check_abort("peer byte 256 rejected by __cluster_map_shared_rank", kOutMap, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) {
        uint8_t* const peer_base = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing, RANK ^ 1u));
        (void)__cluster_map_shared_rank(peer_base + kLogicalBytes, RANK);
      }
    });
  });
  check_abort("peer byte 256 rejected by __cluster_map_shared_multicast", kOutMcast, [] {
    launch2(kLogicalBytes, [] {
      if (T == 0) {
        uint8_t* const peer_base = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing, RANK ^ 1u));
        (void)__cluster_map_shared_multicast(peer_base + kLogicalBytes, 3u);
      }
    });
  });

  // 4. Zero-byte logical dynamic allocation (sm_size == 0) inside padded 8192-byte backing: byte 0 must be rejected by all 5 ops.
  check_ok("sm_size=0 byte 0 predicates false", [] {
    launch2(0u, [] {
      if (T == 0) {
        require(__isCtaShared(dyn_backing) == 0u, "sm_size=0 byte 0 __isCtaShared");
        require(__isClusterShared(dyn_backing) == 0u, "sm_size=0 byte 0 __isClusterShared");
      }
      META;
    });
  });
  check_abort("sm_size=0 byte 0 rejected by __cluster_query_shared_rank", kOutQuery, [] {
    launch2(0u, [] {
      if (T == 0) (void)__cluster_query_shared_rank(dyn_backing);
    });
  });
  check_abort("sm_size=0 byte 0 rejected by __cluster_map_shared_rank", kOutMap, [] {
    launch2(0u, [] {
      if (T == 0) (void)__cluster_map_shared_rank(dyn_backing, RANK ^ 1u);
    });
  });
  check_abort("sm_size=0 byte 0 rejected by __cluster_map_shared_multicast", kOutMcast, [] {
    launch2(0u, [] {
      if (T == 0) (void)__cluster_map_shared_multicast(dyn_backing, 3u);
    });
  });

  std::printf("cluster_dsmem_bounds: %d cases, %d failures\n", cases, failures);
  return failures != 0;
}

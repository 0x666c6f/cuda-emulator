// SPDX-License-Identifier: Apache-2.0
// One ordinary store to the last source byte of a cp.async. Only the compiler tells the race check about it: nothing here
// calls the check's functions. Where the store must not happen, its page is read-only, so it cannot change a byte.
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

namespace {
constexpr uint32_t kSize = 64, kFrom = 16, kTo = 32, kLane = 37;
constexpr uint8_t kStored = 0xe7;

enum When { kPending, kNoCopy, kAfterWait };
const char* const kNames[] = {"copy in flight", "no copy", "after the wait"};
enum Exit { kRight = 0, kWrong = 20, kReturned, kSetup, kElsewhere, kReported, kUnreported };

uint8_t* source;  // a page of its own
size_t page;
alignas(128) uint8_t target[kSize + 4096];
const uint8_t* place;  // of the store

uint8_t input(uint32_t i) { return uint8_t(i ^ 0x5a); }

void kernel(When when, uint32_t width) {
  if (threadIdx.x != kLane) return;
  if (when != kNoCopy) {
    emu::copy_async(target + kTo, source + kFrom, width);
    emu::copies_commit();
  }
  if (when == kAfterWait) emu::copies_wait<0>();
  source[kFrom + width - 1] = kStored;
  if (when == kPending) _exit(kReturned);
}

// The store reached the read-only page. The race check must have counted it, and nothing else, before that.
void refused(int, siginfo_t* info, void*) {
  if (info->si_code != SEGV_ACCERR || info->si_addr != place) _exit(kElsewhere);
#ifdef CUDA_EMU_SHARED_RACES
  if (emu::global_accesses_checked() == 1) _exit(kReported);
#endif
  _exit(kUnreported);
}

[[noreturn]] void run(When when, uint32_t width) {
  for (uint32_t i = 0; i < kSize; ++i) source[i] = input(i);
  place = source + kFrom + width - 1;
  struct sigaction action = {};
  action.sa_sigaction = refused;
  action.sa_flags = SA_SIGINFO;
  if (sigaction(SIGSEGV, &action, nullptr)) _exit(kSetup);
  if (when != kAfterWait && mprotect(source, page, PROT_READ)) _exit(kSetup);
  emu::run_grid(1, 64, kSize, [when, width] { kernel(when, width); });

  bool right = when == kAfterWait;
  for (uint32_t i = 0; i < kSize; ++i) right &= source[i] == (source + i == place ? kStored : input(i));
  for (uint32_t i = 0; i < width; ++i) right &= target[kTo + i] == input(kFrom + i);
#ifdef CUDA_EMU_SHARED_RACES
  right &= emu::global_accesses_checked() == 2;  // the copy's read at the wait, and the store
#endif
  _exit(right ? kRight : kWrong);
}

// The whole message. Only the address of the code may be any.
bool names_the_store(const std::string& said, uint32_t width) {
  const std::string head = "cuda_emu: this write (code 0x";
  char tail[256];
  snprintf(tail, sizeof tail,
           ") changes the source of a cp.async in flight, in global memory at byte %u: 1 of its %u bytes, group 0; "
           "global registration 0 (block 0.0.0, thread 37, warp 1, lane 5)\n",
           kFrom + width - 1, width);
  if (said.compare(0, head.size(), head) != 0) return false;
  const size_t end = said.find_first_not_of("0123456789abcdef", head.size());
  return end != std::string::npos && end > head.size() && said.compare(end, std::string::npos, tail) == 0;
}

// `code` is the declared exit code, or -1 where the race check must stop the process.
bool judge(When when, uint32_t width, int code) {
  int fd[2], status;
  if (pipe(fd) != 0) return false;
  const pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    dup2(fd[1], 2);
    close(fd[0]);
    close(fd[1]);
    run(when, width);
  }
  close(fd[1]);
  std::string said;
  char chunk[512];
  for (ssize_t n; (n = read(fd[0], chunk, sizeof chunk)) > 0;) said.append(chunk, size_t(n));
  close(fd[0]);
  if (waitpid(pid, &status, 0) != pid) return false;
  const bool right = code < 0 ? WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && names_the_store(said, width)
                              : WIFEXITED(status) && WEXITSTATUS(status) == code && said.empty();
  if (!right) {
    fprintf(stderr, "%u bytes, %s: declared %d, status 0x%x, stderr: %s\n", width, kNames[when], code, unsigned(status),
            said.c_str());
  }
  return right;
}
}  // namespace

// stops: the race check looks at copies in flight. reported: it does not. unreported: there is no race check.
int main(int argc, char** argv) {
  const std::string mode = argc == 2 ? argv[1] : "";
#ifdef CUDA_EMU_SHARED_RACES
  if (mode != "stops" && mode != "reported") return 2;
  const int store = kReported;
#else
  if (mode != "unreported") return 2;
  const int store = kUnreported;
#endif
  emu::require_build();
  emu::shared_region(target, sizeof target);
  page = size_t(sysconf(_SC_PAGESIZE));
  void* const memory = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) return 2;
  source = static_cast<uint8_t*>(memory);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(source, kSize);
#endif
  unsigned right = 0;
  for (uint32_t width : {4u, 8u, 16u}) {
    right += judge(kPending, width, mode == "stops" ? -1 : store);
    right += judge(kNoCopy, width, store);
    right += judge(kAfterWait, width, kRight);
  }
  printf("%s: %u of 9 as declared\n", mode.c_str(), right);
  return right != 9;
}

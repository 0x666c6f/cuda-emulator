// SPDX-License-Identifier: Apache-2.0
// One case in a process of its own: what it printed, and how it ended.
#pragma once
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

inline int wrong = 0, cases = 0;

// `error`: the words behind "cuda_emu: " that the process must stop with, or null if it must run to its end. Behind a * they can be anywhere in the message.
inline void one(const std::string& name, const char* error, const std::function<void()>& run) {
  cases++;
  int ends[2];
  if (pipe(ends)) exit(2);
  fflush(nullptr);
  const pid_t child = fork();
  if (child < 0) exit(2);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(20);
    dup2(ends[1], 2);
    close(ends[0]);
    close(ends[1]);
    run();
    _exit(0);
  }
  close(ends[1]);
  std::string text;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) text.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(child, &status, 0) != child) exit(2);
  const bool ok = error ? WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && text.rfind("cuda_emu: ", 0) == 0 &&
                              (*error == '*' ? text.find(error + 1) != text.npos : text.compare(10, strlen(error), error) == 0)
                        : WIFEXITED(status) && !WEXITSTATUS(status) && text.empty();
  if (ok) return;
  wrong++;
  printf("WRONG %s: want %s, got status %x: %s\n", name.c_str(), error ? error : "a run to the end", unsigned(status), text.c_str());
}

inline int told() {
  printf("%d cases, %d not as declared\n", cases, wrong);
  return wrong != 0;
}

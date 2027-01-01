// SPDX-License-Identifier: Apache-2.0
// Runs the programs of cases.inc with the Driver and the Runtime, and prints
// after each step the result and how often each destructor ran. A GB10 runs
// destructors in a thread of its own, so each step waits: argv[1] in ms.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <thread>

static std::atomic<int> ran[2];
static void done(void* p) { ++ran[p == &ran[1]]; }
static bool rt;
#define API(name, ...) (rt ? static_cast<int>(cuda##name(__VA_ARGS__)) : static_cast<int>(cu##name(__VA_ARGS__)))
#define OK(x) do { if (const int e = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, e); exit(2); } } while (0)

static int add_empty(CUgraph g) {
  CUgraphNode n;
  return rt ? static_cast<int>(cudaGraphAddEmptyNode(&n, g, nullptr, 0)) : static_cast<int>(cuGraphAddEmptyNode(&n, g, nullptr, 0));
}

static void run(const char* text, int wait_ms) {
  std::map<std::string, CUuserObject> obj;
  std::map<std::string, CUgraph> graph;
  std::map<std::string, CUgraphExec> exec;
  std::map<std::string, CUgraphNode> child;
  ran[0] = ran[1] = 0;
  std::istringstream steps(text);
  for (std::string step; std::getline(steps, step, ';');) {
    std::istringstream in(step);
    std::string op, a, b, c;
    in >> op >> a >> b >> c;
    const std::string& count = op == "new" || op == "keep" || op == "drop" ? b : c;
    const unsigned int n = count.empty() ? 0 : static_cast<unsigned int>(strtoul(count.c_str(), nullptr, 10));
    int r = -1;
    if (op == "new") r = API(UserObjectCreate, &obj[a], &ran[a == "B"], done, n, 1);
    if (op == "keep") r = API(UserObjectRetain, obj.at(a), n);
    if (op == "drop") r = API(UserObjectRelease, obj.at(a), n);
    if (op == "give") r = API(GraphRetainUserObject, graph.at(a), obj.at(b), n, 0);
    if (op == "move") r = API(GraphRetainUserObject, graph.at(a), obj.at(b), n, 1);
    if (op == "take") r = API(GraphReleaseUserObject, graph.at(a), obj.at(b), n);
    if (op == "graph" || op == "graph2") {
      r = API(GraphCreate, &graph[a], 0);
      OK(add_empty(graph[a]));
      if (op == "graph2") OK(add_empty(graph[a]));
    }
    if (op == "clone") r = API(GraphClone, &graph[a], graph.at(b));
    if (op == "child") r = API(GraphAddChildGraphNode, &child[a], graph.at(a), nullptr, 0, graph.at(b));
    if (op == "remove") r = API(GraphDestroyNode, child.at(a));
    if (op == "free") r = API(GraphDestroy, graph.at(a));
    if (op == "exec") r = rt ? static_cast<int>(cudaGraphInstantiate(&exec[a], graph.at(b), 0)) : static_cast<int>(cuGraphInstantiate(&exec[a], graph.at(b), 0));
    if (op == "end") r = API(GraphExecDestroy, exec.at(a));
    if (op == "setchild") r = API(GraphExecChildGraphNodeSetParams, exec.at(a), child.at(b), graph.at(c));
    if (op == "update") {
      cudaGraphExecUpdateResultInfo x;
      CUgraphExecUpdateResultInfo y;
      r = rt ? static_cast<int>(cudaGraphExecUpdate(exec.at(a), graph.at(b), &x)) : static_cast<int>(cuGraphExecUpdate(exec.at(a), graph.at(b), &y));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
    printf(" %s=%d/%d%d", op.c_str(), r, ran[0].load(), ran[1].load());
  }
  printf("\n");
}

static void create(const char* name, CUhostFn fn, unsigned int n, unsigned int flags) {
  CUuserObject o = reinterpret_cast<CUuserObject>(8);
  const int r = API(UserObjectCreate, &o, nullptr, fn, n, flags);
  printf(" %s %d %s", name, r, o == reinterpret_cast<CUuserObject>(8) ? "kept" : "set");
}

int main(int argc, char** argv) {
  const int wait_ms = argc > 1 ? atoi(argv[1]) : 40;
  CUcontext ctx;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  for (int k = 0; k < 2; ++k) {
    rt = k == 1;
    const char* api = rt ? "runtime" : "driver";
    printf("%s create", api);
    create("good", done, 1, 1);
    create("no_destructor", nullptr, 1, 1);
    create("count_0", done, 0, 1);
    for (unsigned int f : {0u, 2u, 3u}) create(("flags_" + std::to_string(f)).c_str(), done, 1, f);
    printf(" no_output %d\n", API(UserObjectCreate, nullptr, nullptr, done, 1, 1));
    int i = 0;
#define CASE(text) printf("%s %d", api, i++); run(text, wait_ms); fflush(stdout);
#include "cases.inc"
  }
  return 0;
}

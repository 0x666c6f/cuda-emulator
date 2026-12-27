// Minimal host stand-ins for the arguments touched by spk_columns_w2.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

using SpkStatus = int;
enum { X_MXFP4, SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED };

struct Weight {
  int aux;
};
struct SpkExpertArgs {
  Weight experts;
  uint32_t rows;
};
struct SpkRt {
  const SpkExpertArgs* args;
  uint32_t counter;
};
struct ExpP {
  const void* x;
  uint32_t* next;
  uint32_t rows;
};

alignas(16) static char hidden;
static SpkRt rt;

static bool spk_by_column(Weight w) {
  return w.aux == SPK_AUX_W2_COLUMNS || w.aux == SPK_AUX_W2_CROWDED;
}

template <int Format>
static SpkStatus expert_stages(SpkRt* r, const SpkExpertArgs* a, const char* name, ExpP& p1, ExpP& p2) {
  static_assert(Format == X_MXFP4);
  if (r != &rt || a != rt.args) return -1;
  std::printf("stage(%s) ", name);
  p1 = {nullptr, nullptr, 0};
  p2 = {&hidden, &rt.counter, a->rows};
  return 0;
}

// A queue pointer must retain its identity or be cleared. No pointee is read.
static void record(SpkRt* r, const ExpP& p) {
  const char* next = !p.next ? "null" : p.next == &rt.counter ? "counter" : "unknown";
  std::printf(" rt=%d h=%d rows=%u next=%s", r == &rt, p.x == &hidden, p.rows, next);
}

template <int Order, uint32_t AH, bool Crowded>
static SpkStatus launch_columns(SpkRt* r, const ExpP& p, bool dependent) {
  std::printf("columns<%d,%u,%d> dep=%d", Order, AH, Crowded, dependent);
  record(r, p);
  return 17;
}

static SpkStatus launch_columns_gemm(SpkRt* r, const ExpP& p) {
  std::printf("gemm");
  record(r, p);
  return 23;
}

#define SPK_TRY(call) do { if ((call) != 0) return -1; } while (false)
#define SPK_REQUIRE(runtime, condition, message) do { if (!(condition)) return -2; } while (false)
namespace original {
#include "original.inc"
}
namespace mutant {
#include "mutant.inc"
}
#undef SPK_REQUIRE
#undef SPK_TRY

int main() {
  for (auto select : {original::spk_columns_w2, mutant::spk_columns_w2}) {
    for (uint32_t rows : {1u, 2u, 600u, 601u, 700u}) {
      for (int aux : {SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED}) {
        SpkExpertArgs a{{aux}, rows};
        rt.args = &a;
        for (bool lines : {false, true}) {
          for (bool queue : {false, true}) {
            std::printf("%s %u %d %d %d ", select == original::spk_columns_w2 ? "base" : "mutant",
                        rows, aux == SPK_AUX_W2_CROWDED, lines, queue);
            const auto status = select(&rt, &a, lines, queue);
            std::printf(" status=%d\n", status);
          }
        }
        rt.args = nullptr;
      }
    }
  }
}

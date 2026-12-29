// GNU/Linux. Only the syntax probe is meant to compile on the old headers.
#include <atomic>
#include <thread>

#include "api.h"
#include "cuda_builtins.h"

namespace {
static_assert(CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);
static_assert(sizeof(uint2) == 8 && sizeof(float2) == 8 && alignof(uint2) == 4 && alignof(float2) == 4);
static_assert(sizeof(uint4) == 16 && sizeof(float4) == 16 && alignof(uint4) == 16 && alignof(float4) == 16);
static_assert(sizeof(uint3) == 12 && alignof(uint3) == 4);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

template <class T, class = void> struct loadable : std::false_type {};
template <class T> struct loadable<T, std::void_t<decltype(__ldg<T>(std::declval<const T*>()))>>
    : std::true_type {};
static_assert(loadable<uint2>::value && !loadable<uint3>::value && !loadable<const uint3>::value,
              "do not run address probes with old headers");

alignas(128) thread_local unsigned char shared[4096];

template <class V>
bool endpoints(V first, V last) {
  alignas(16) V data[3] = {first, {}, last};
  V result[3]{};
  unsigned seen = 0;
  emu::weights(data, sizeof data);
  emu::run_grid(1, 32, 0, [&] {
    const uint3 t = threadIdx, b = blockIdx;
    if (t.y || t.z || b.x || b.y || b.z) return;
    if (t.x == 0) {
      result[0] = __ldg(data);
      seen |= 1;
    }
    if (t.x == 31) {
      result[1] = __ldg<V>(data + 2);
      seen |= 2;
    }
  });
  // Moving the registration start by four leaves the last address aligned.
  emu::weights(reinterpret_cast<const unsigned char*>(&data) + 4, sizeof data - 4);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 7) {
      result[2] = __ldg(data + 2);
      seen |= 4;
    }
  });
  return seen == 7 && !memcmp(&result[2], &last, sizeof last) && fwrite(result, sizeof(V), 2, stdout) == 2;
}

bool scalars() {
  struct alignas(16) Row {
    uint8_t bytes[2];
    uint16_t half;
    uint32_t word;
    float value;
  } row{{0, 0xa5}, 0x7b2c, 0xd34f9021, -0.0f};
  static_assert(offsetof(Row, word) == 4);
  emu::weights(&row, sizeof row);
  bool ok = false;
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 4)
      ok = __ldg(row.bytes + 1) == 0xa5 && __ldg(&row.half) == 0x7b2c &&
           __ldg<uint32_t>(&row.word) == 0xd34f9021 && __float_as_uint(__ldg(&row.value)) == 0x80000000u;
  });
  return ok;
}

// One launch in which lane 5 loads. L is V or const V.
template <class L, class V>
V take(const V* address) {
  V result{};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 5) result = __ldg<L>(address);
  });
  return result;
}

// Raw words that name their type, array and element. As floats they are ordinary numbers.
template <class V>
V made(uint32_t type, uint32_t set, uint32_t element) {
  uint32_t words[sizeof(V) / 4];
  for (uint32_t i = 0; i < sizeof(V) / 4; ++i) words[i] = 0x2000005a | type << 24 | set << 20 | element << 16 | i << 8;
  V value;
  memcpy(&value, words, sizeof value);
  return value;
}

// Two host threads, each inside a launch while the other one is, with a registration of its own.
// Then the first clears its own, and the second still loads. A shared registration stops one of them.
template <class V>
void two_threads(const V (&a)[3], const V (&b)[3], V* out) {
  std::atomic<int> inside{0}, cleared{0};
  const auto together = [&inside](const V* address, V& result) {
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 9) return;
      ++inside;
      while (inside.load() < 2) std::this_thread::yield();  // the caller's time limit ends it
      result = __ldg(address);
    });
  };
  std::thread second([&] {
    emu::shared_region(shared, sizeof shared);  // this thread's own
    emu::weights(b, sizeof b);
    together(b + 2, out[1]);
    while (!cleared.load()) std::this_thread::yield();
    out[2] = take<V>(b);
  });
  emu::weights(a, sizeof a);
  together(a + 2, out[0]);
  emu::weights(nullptr, 0);
  cleared = 1;
  second.join();
}

// How long a registration holds, and that it is a range and no copy. Every address is one of a live object.
template <class V>
bool lifetime(uint32_t type) {
  alignas(16) V a[3], b[3];
  for (uint32_t i = 0; i < 3; ++i) a[i] = made<V>(type, 0, i), b[i] = made<V>(type, 1, i);
  if (reinterpret_cast<uintptr_t>(a + 1) % 16 != sizeof(V) % 16) return false;  // 8 for two components
  // Each word is out before the next load, so what a stop leaves tells which load it was.
  const auto tell = [](const V& value) { return fwrite(&value, sizeof value, 1, stdout) == 1 && fflush(stdout) == 0; };
  emu::weights(a, sizeof a);
  if (!tell(take<V>(a + 1)) || !tell(take<const V>(a + 1)) || !tell(take<V>(a + 2))) return false;
  a[1] = made<V>(type, 2, 1);
  if (!tell(take<V>(a + 1))) return false;
  emu::weights(b, sizeof b);
  b[1] = made<V>(type, 3, 1);
  if (!tell(take<V>(b + 1))) return false;
  emu::weights(nullptr, 0);
  emu::weights(a, sizeof a);
  if (!tell(take<V>(a))) return false;
  V both[3]{};
  two_threads(a, b, both);
  return tell(both[0]) && tell(both[1]) && tell(both[2]);
}

// What a call that must be refused asks. No load follows, whatever the answer: a refusal ends the process,
// and what passes comes to the line below. The others leave out a check, to show that this tells it.
struct Real {
  template <class T> static void ask(const T* p) { emu::check_load<T>(p); }
};
struct NoRange {
  template <class T> static void ask(const T* p) {
    if (reinterpret_cast<uintptr_t>(p) % sizeof(T)) emu::stop("__ldg: misaligned vector weight");
  }
};
struct NoAlignment {
  template <class T> static void ask(const T* p) { emu::check_weight(p, sizeof(T)); }
};
struct Nothing {
  template <class T> static void ask(const T*) {}
};
template <class Check, class T>
int asked(const T* address) {
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) Check::template ask<T>(address);
  });
  fputs("passed the load check\n", stdout);
  return 3;
}

// Ranges that are over, or another host thread's, and the last address there is. Never loaded from.
template <class Check, class V>
int range_refused(const char* mode) {
  alignas(16) V a[3]{}, b[3]{};
  emu::weights(a, sizeof a);
  if (!strcmp(mode, "top")) return asked<Check, V>(reinterpret_cast<const V*>(uintptr_t(0) - sizeof(V)));  // ends at 2^64
  (void)take<V>(a + 1);
  if (!strcmp(mode, "replaced")) {
    emu::weights(b, sizeof b);
    return asked<Check, V>(a + 1);
  }
  if (!strcmp(mode, "cleared")) {
    emu::weights(nullptr, 0);
    return asked<Check, V>(a + 1);
  }
  const bool other = !strcmp(mode, "other");
  if (!other && strcmp(mode, "ownclear")) return 2;
  if (!other) emu::weights(nullptr, 0);
  const V* const theirs = other ? b : a;
  std::atomic<int> step{0};
  std::thread second([&] {
    emu::weights(theirs, sizeof a);
    step = 1;
    while (step.load() < 2) std::this_thread::yield();  // its registration is live during the check
  });
  while (step.load() < 1) std::this_thread::yield();
  const int rc = asked<Check, V>(theirs + 1);
  step = 2;
  second.join();
  return rc;
}

// The addresses of the first refusals. Some are no address of an object of this type, and none is ever loaded from.
template <class Check, class V>
int refuse(const char* mode) {
  constexpr size_t width = sizeof(V);
  struct alignas(16) Storage { uint32_t pad; V member; alignas(16) V tail; };
  static_assert(sizeof(Storage) <= 64);
  static Storage data{};
  const uintptr_t base = reinterpret_cast<uintptr_t>(&data);
  const V* address = &data.member;
  emu::weights(&data, sizeof data);
  const auto is = [mode](const char* name) { return !strcmp(mode, name); };
  const bool constant = is("const4"), member = constant || is("host4");
  if (member && width != 8) return 2;
  if (member || is("plus4") || is("plus8") || is("both")) {
    const size_t offset = is("plus8") ? 8 : 4;
    if constexpr (width == 8) {
      static_assert(offsetof(Storage, member) == 4);
      if (offset != 4) return 2;  // real host object at +4
    } else {
      // GNU flat address token only. No reference or object at this offset.
      address = reinterpret_cast<const V*>(base + offset);
    }
    if (reinterpret_cast<uintptr_t>(address) != base + offset || offset + width > sizeof data) return 2;
    if (is("both")) emu::weights(&data, offset + width - 1);
  } else {
    address = &data.tail;
    const size_t pos = reinterpret_cast<uintptr_t>(address) - base;
    if (pos % width || pos + width > sizeof data) return 2;
    if (is("below")) emu::weights(reinterpret_cast<const void*>(base + pos + 1), width);
    else if (is("short")) emu::weights(&data, pos + width - 1);
    else if (is("empty")) emu::weights(address, 0);
    else if (is("none")) emu::weights(nullptr, 0);
    else if (is("wrap")) emu::weights(&data, SIZE_MAX);
    else return 2;
  }
  return constant ? asked<Check, const V>(address) : asked<Check, V>(address);
}
template <class Check>
int refusal(const char* type, const char* mode) {
  bool over = false;
  for (const char* name : {"top", "replaced", "cleared", "other", "ownclear"}) over |= !strcmp(mode, name);
  if (!strcmp(type, "uint2")) return over ? range_refused<Check, uint2>(mode) : refuse<Check, uint2>(mode);
  if (!strcmp(type, "float2")) return over ? range_refused<Check, float2>(mode) : refuse<Check, float2>(mode);
  if (!strcmp(type, "uint4")) return over ? range_refused<Check, uint4>(mode) : refuse<Check, uint4>(mode);
  if (!strcmp(type, "float4")) return over ? range_refused<Check, float4>(mode) : refuse<Check, float4>(mode);
  return 2;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc == 1) {
    const bool ok = scalars() &&
        endpoints<uint2>({0x01234567, 0x89abcdef}, {0xfedcba98, 0x76543210}) &&
        endpoints<float2>({-0.0f, 1.5f}, {-2.25f, +0.0f}) &&
        endpoints<uint4>({0x10203040, 0x51627384, 0x95a6b7c8, 0xd9eafb0c},
                         {0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00}) &&
        endpoints<float4>({+0.0f, -0.0f, 0.125f, -3.5f}, {-8.0f, 16.25f, -0.0f, +0.0f});
    return ok && fflush(stdout) == 0 ? 0 : 1;
  }
  if (argc == 2 && !strcmp(argv[1], "lifetime")) {
    const bool ok = lifetime<uint2>(0) && lifetime<float2>(1) && lifetime<uint4>(2) && lifetime<float4>(3);
    return ok && fflush(stdout) == 0 ? 0 : 1;
  }
  if (argc == 3) return refusal<Real>(argv[1], argv[2]);
  if (argc != 4) return 2;
  if (!strcmp(argv[3], "no-range")) return refusal<NoRange>(argv[1], argv[2]);
  if (!strcmp(argv[3], "no-alignment")) return refusal<NoAlignment>(argv[1], argv[2]);
  if (!strcmp(argv[3], "nothing")) return refusal<Nothing>(argv[1], argv[2]);
  return 2;
}

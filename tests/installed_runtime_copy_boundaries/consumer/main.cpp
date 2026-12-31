#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// The destination has guards on both sides of a 17-byte copy region. The
// source has a leading guard and one additional byte, which lets the negative
// control request 18 bytes while retaining the 17-byte oracle.
constexpr size_t kSourceLeading = 3;
constexpr size_t kCopyBytes = 17;
constexpr size_t kSourceSize = kSourceLeading + kCopyBytes + 1;
constexpr size_t kLeading = 5;
constexpr size_t kTrailing = 9;
constexpr size_t kDestinationSize = kLeading + kCopyBytes + kTrailing;
constexpr uint8_t kSourceExtra = 0xF1;

std::array<uint8_t, kSourceSize> make_source() {
  std::array<uint8_t, kSourceSize> source{};
  source.fill(0xC7);
  for (size_t i = 0; i < kCopyBytes; ++i) {
    source[kSourceLeading + i] = static_cast<uint8_t>(0x10u + i);
  }
  source[kSourceLeading + kCopyBytes] = kSourceExtra;
  return source;
}

std::array<uint8_t, kDestinationSize> make_destination() {
  std::array<uint8_t, kDestinationSize> destination{};
  destination.fill(0xA5);
  for (size_t i = 0; i < kCopyBytes; ++i) {
    destination[kLeading + i] = 0x5A;
  }
  return destination;
}

// Return 0 for a match, 1 for a byte mismatch, and 2 for an operational error.
int copy_case(bool one_byte_overcopy) {
  auto source = make_source();
  auto destination = make_destination();
  const auto source_before = source;
  auto expected = destination;
  for (size_t i = 0; i < kCopyBytes; ++i) {
    expected[kLeading + i] = source[kSourceLeading + i];
  }

  const size_t count = kCopyBytes + (one_byte_overcopy ? 1u : 0u);
  const cudaError_t status = cudaMemcpy(destination.data() + kLeading,
                                        source.data() + kSourceLeading, count,
                                        cudaMemcpyHostToHost);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: cudaMemcpy returned %s (%d), expected cudaSuccess\n",
                 one_byte_overcopy ? "one-byte-overcopy" : "nominal",
                 cudaGetErrorString(status), static_cast<int>(status));
    return 2;
  }
  if (source != source_before) {
    std::fprintf(stderr, "%s: source bytes changed during cudaMemcpy\n",
                 one_byte_overcopy ? "one-byte-overcopy" : "nominal");
    return 2;
  }

  size_t mismatch = destination.size();
  for (size_t i = 0; i < destination.size(); ++i) {
    if (destination[i] != expected[i]) {
      mismatch = i;
      break;
    }
  }
  if (one_byte_overcopy) {
    const size_t first_trailing_guard = kLeading + kCopyBytes;
    if (mismatch != first_trailing_guard) {
      std::fprintf(stderr,
                   "one-byte-overcopy did not produce the required first-trailing-guard mismatch\n");
      return 3;
    }
    std::fprintf(stderr,
                 "one-byte-overcopy mismatch at byte %zu (first trailing guard): got 0x%02x, want 0x%02x\n",
                 mismatch, static_cast<unsigned>(destination[mismatch]),
                 static_cast<unsigned>(expected[mismatch]));
    return 1;
  }
  if (mismatch != destination.size()) {
    std::fprintf(stderr,
                 "nominal mismatch at byte %zu: got 0x%02x, want 0x%02x\n",
                 mismatch, static_cast<unsigned>(destination[mismatch]),
                 static_cast<unsigned>(expected[mismatch]));
    return 1;
  }

  std::printf(
      "nominal: %zu copied bytes matched; %zu destination bytes and %zu source bytes compared; %zu leading and %zu trailing destination guard bytes unchanged\n",
      kCopyBytes, kDestinationSize, kSourceSize, kLeading, kTrailing);
  return 0;
}

bool zero_count_case() {
  auto source = make_source();
  auto destination = make_destination();
  const auto source_before = source;
  const auto destination_before = destination;
  const cudaMemcpyKind kind = cudaMemcpyHostToHost;
  const struct {
    void* dst;
    const void* src;
    const char* name;
  } cases[] = {
      {nullptr, nullptr, "null/null"},
      {destination.data(), nullptr, "non-null/null"},
      {nullptr, source.data(), "null/non-null"},
      {destination.data(), source.data(), "non-null/non-null"},
  };

  for (const auto& test : cases) {
    const cudaError_t status = cudaMemcpy(test.dst, test.src, 0, kind);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "zero count %s: %s (%d), expected cudaSuccess\n",
                   test.name, cudaGetErrorString(status), static_cast<int>(status));
      return false;
    }
    if (source != source_before || destination != destination_before) {
      std::fprintf(stderr, "zero count %s changed a byte\n", test.name);
      return false;
    }
  }

  // CUDA 13.5 defines an invalid copy direction as
  // cudaErrorInvalidMemcpyDirection. Validation must not write either buffer.
  const cudaError_t status = cudaMemcpy(destination.data(), source.data(), 1,
                                        static_cast<cudaMemcpyKind>(99));
  if (status != cudaErrorInvalidMemcpyDirection) {
    std::fprintf(stderr, "invalid kind: got %s (%d), expected cudaErrorInvalidMemcpyDirection\n",
                 cudaGetErrorString(status), static_cast<int>(status));
    return false;
  }
  if (source != source_before || destination != destination_before) {
    std::fprintf(stderr, "invalid kind changed a byte\n");
    return false;
  }

  std::puts(
      "zero count: four host-to-host pointer combinations returned cudaSuccess with no writes; invalid kind: cudaErrorInvalidMemcpyDirection with no writes");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--one-byte-overcopy") == 0) {
    return copy_case(true);
  }
  if (argc != 1) {
    std::fprintf(stderr, "usage: %s [--one-byte-overcopy]\n", argv[0]);
    return 64;
  }
  if (copy_case(false) != 0 || !zero_count_case()) return 1;
  std::puts("installed runtime copy boundaries: PASS");
  std::puts("zero count and invalid kind: PASS");
  return 0;
}

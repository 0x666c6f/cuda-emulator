// SPDX-License-Identifier: Apache-2.0
// Check complete files, including untouched bytes, without any emulator headers.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using U = uint32_t;
using Bytes = unsigned char;

static std::vector<U> load(const char* name, size_t count) {
  std::vector<U> values(count);
  FILE *f = fopen(name, "rb");
  if (!f || fread(values.data(), 4, count, f) != count ||
      fgetc(f) != EOF || !feof(f) || ferror(f) || fclose(f)) std::exit(2);
  return values;
}

static U votes() {
  constexpr U sizes[] = {32, 64, 96, 256, 512, 1024};
  constexpr U rows = 1984 * 112;
  const auto in = load("barrier.in", rows * 2);
  const auto out = load("barrier.out", rows * 96);
  U errors = 0, offset = 0, altered = 0, ids = 0;
  for (U threads : sizes) {
    for (U t = 0; t < 16; ++t) {
      for (U b = 0; b < 7; ++b) {
        U population = 0;
        for (U i = 0; i < threads; ++i) population += in[2 * (offset + i) + 1] != 0;
        for (U j = 0; j < 48; ++j) {
          const U id = (5 * t + j + b) & 15u;
          ids |= 1u << id;
          const U expect[8] = {id, id, population, threads - population, population == threads,
                               population == 0, population != 0, population != threads};
          for (U i = 0; i < threads; ++i) {
            const U word = (offset + i) * 96 + 2 * j;
            const U source = (threads / 2 + i + 7 * j + t) % threads;
            const U data = in[2 * (offset + source)] ^ (0x9e3779b9u * j);
            if (out[word] != expect[j % 8] || out[word+1] != data) {
              if (errors < 4)
                printf("offset=%u variant=%u expected=%u/%08x actual=%u/%08x\n", offset+i, j, expect[j%8],
                       data, out[word], out[word+1]);
              ++errors;
            }
            altered += j % 8 == 3 && out[word] != population;
          }
        }
        offset += threads;
      }
    }
  }
  printf("%u barrier observations, %u errors, %u reject losing predicate inversion\n", 48 * offset, errors, altered);
  if (offset != rows || ids != 65535 || !altered) std::exit(3);
  return errors;
}

static U copies() {
  constexpr U rows = 4096;
  const auto src = load("copy.in", rows * 12);
  const auto dst = load("copy.out", rows * 1540);
  U errors = 0, data = 0, zero = 0, guards = 0, zero_ignored = 0;
  for (U i = 0; i < rows; ++i) {
    const U* record = dst.data() + 1540 * i;
    const U* policy = record + 1536;
    if (policy[0] || policy[1] != (i & 1 ? 0x12f00000u : 0x14f00000u) ||
        policy[2] != 1 || policy[3] != src[12*i]) ++errors;
    for (U j = 0; j < 64; ++j) {
      const U width = j < 48 ? 4u << (j % 3) : 16;
      for (U part = 0; part < 3; ++part) {
        const U written = part == 0 ? width : part == 1 ? i % (width + 1) : i & 2 ? 0 : width;
        const auto* observed = reinterpret_cast<const Bytes*>(record + 24 * j + 8 * part);
        const auto* input = reinterpret_cast<const Bytes*>(src.data() + 12 * i + 4 * part);
        for (U k = 0; k < 32; ++k) {
          const U sentinel = 0xca000000u ^ (j << 14) ^ ((k / 4 + 8 * part) << 8) ^ i;
          const Bytes reference = k < written ? input[k] : k < width ? 0 : Bytes(sentinel >> (8 * (k % 4)));
          if (observed[k] != reference) {
            if (errors < 4) printf("copy row=%u variant=%u part=%u byte=%u expected=%u actual=%u\n",
                                   i, j, part, k, reference, observed[k]);
            ++errors;
          }
          data += k < written;
          zero += k >= written && k < width;
          guards += k >= width;
          zero_ignored += part == 2 && k < width && observed[k] != input[k];
        }
      }
    }
  }
  printf("%u copied, %u zero, %u guard bytes, %u errors, ignoring the predicate changes %u bytes\n",
         data, zero, guards, errors, zero_ignored);
  if (data + zero + guards != rows * 1536 * 4 || !(zero_ignored && guards && data)) std::exit(4);
  return errors;
}

int main() {
  const U failures = votes() + copies();
  return failures != 0;
}

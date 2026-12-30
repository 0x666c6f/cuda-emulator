// The samples of aniso_samples.cu by the rule of a GB10. It has the reads that the emulator rejects too.   aniso_samples [FAULT [LINE]]
//
// The rule: the ratio is length / width, where the width is at least one texel of the first level, and at most maxAnisotropy. It is taken as
// a difference of logarithms, as the level is. With ANISO_DIAGONAL the footprints are at any angle
// (aniso_diagonal.txt), and with ANISO_LEANING too the derivatives lean to each other (aniso_leaning.txt).
#include "aniso_places.h"

#include <stdio.h>
#include <stdlib.h>

/* What a read gives each column, row and stripe. */
static void weigh(const fixture::Shape& s, const fixture::Read& r, unsigned limit, bool linear, cudaTextureAddressMode mode, int fault, float* out) {
  for (int i = 0; i < fixture::kNumbers; i++) out[i] = 0;
  for (const Tap& tap : taps_of(s, r, limit, linear, {mode, mode}, fault))
    for (int i = 0; i < 4; i++) {
      const float weight = float(tap.weight[i]) / 1024;
      out[tap.x[i] % fixture::kPeriod] += weight;
      out[20 + tap.y[i] % fixture::kPeriod] += weight;
      if (fixture::kNumbers == 60) out[40 + (tap.x[i] + tap.y[i]) % fixture::kPeriod] += weight;
    }
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : RIGHT, only = argc > 2 ? atoi(argv[2]) : -1;
  if (fault < 0 || fault >= SAMPLE_FAULTS) return 9;
  int number = 0;
  for (int shape = 0; shape < fixture::kShapeCount; shape++) {
    const fixture::Shape& s = fixture::kShapes[shape];
    const std::vector<fixture::Read> all = fixture::reads(shape);
    for (int way = 0; way < 4; way++)
      for (const unsigned limit : fixture::kLimits) {
        std::vector<float> weights(fixture::kReads * fixture::kNumbers);
        for (int i = 0; i < fixture::kReads; i++)
          weigh(s, all[i], limit, way & 1, way & 2 ? cudaAddressModeWrap : cudaAddressModeClamp, fault, &weights[i * fixture::kNumbers]);
        if (number == only)
          for (size_t i = 0; i < weights.size(); i++) printf("%.9g%c", weights[i], i % fixture::kNumbers == fixture::kNumbers - 1 ? '\n' : ' ');
        printf("%d %s/%s/%s/%u %016llx\n", number++, s.name, way & 1 ? "linear" : "point", way & 2 ? "wrap" : "clamp", limit, fixture::digest(weights));
      }
  }
  return 0;
}

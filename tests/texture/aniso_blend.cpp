// The blend of aniso_blend.cu by the rule of a GB10. It has the reads that the emulator rejects too.   aniso_blend [FAULT [LINE]]
//
// The rule: the texels of all samples are one weighted sum, rounded once. The four texels of a sample are a group, as the four of a read
// with one sample are, with weights in 1/1024 in place of 1/256. With ANISO_LEVELS there is a linear filter between levels: then the samples
// of the next level come after those of the level before. Each line ends with a digest of the places and weights: no fault here
// changes it.
#include "aniso_sum.h"

#include <stdio.h>
#include <stdlib.h>
#include <string>
/* The texels of a read in another order, or with those of a wrong level: the samples stay where they are. */
static void misplace(std::vector<Tap>& taps, std::vector<Tap>& texels_of, int fault) {
  size_t before = 0;
  while (before < taps.size() && taps[before].level == taps[0].level) before++;
  if (fault == NEXT_FIRST) std::rotate(taps.begin(), taps.begin() + before, taps.end());
  if (fault == IN_TURNS) {
    std::vector<Tap> turns;
    for (size_t i = 0; i < before; i++) {
      turns.push_back(taps[i]);
      if (before + i < taps.size()) turns.push_back(taps[before + i]);
    }
    taps = turns;
  }
  texels_of = taps;
  if (fault == WRONG_LEVEL)
    for (Tap& tap : texels_of) tap.level = taps[0].level + (tap.level == taps[0].level); // one is taken for the other
}
/* The address modes of x and y. Swapped, mirror is border and border is mirror, or wrap and clamp. */
static std::array<cudaTextureAddressMode, 2> modes_of(int way, bool swapped) {
#ifdef ANISO_EDGES
  const cudaTextureAddressMode modes[2] = {cudaAddressModeMirror, cudaAddressModeBorder};
#else
  const cudaTextureAddressMode modes[2] = {cudaAddressModeClamp, cudaAddressModeWrap};
#endif
  const fixture::Address* const in = fixture::kWays[way / 2].in;
  return {modes[in[0] ^ swapped], modes[in[1] ^ swapped]};
}
/* The border color in the bits of a texel, as cudaCreateTextureObject has it. */
static uint32_t border_of(int format, int channel) {
  const float v = fixture::kBorderColor[channel];
  const uint32_t width = uint32_t(fixture::bits_of(format));
  if (fixture::is_srgb(format) && channel < 3) return srgb_code(v);
  const Class kind = fixture::is_float(format) ? (width == 16 ? Class::F16 : Class::F32) : format == fixture::SNORM8 || format == fixture::SNORM16 ? Class::Snorm : Class::Unorm;
  return border_bits({4, width, kind}, v);
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : BLENDED, only = argc > 2 ? atoi(argv[2]) : -1;
  if (fault < 0 || fault >= WRONG_FACE) return 9;
  const int begin = argc == 5 ? atoi(argv[3]) : 0;
  const int end = argc == 5 ? atoi(argv[4]) : fixture::FORMATS;
  if ((argc != 5 && argc > 3) || begin < 0 || begin >= end || end > fixture::FORMATS) return 9;
  constexpr int rows = fixture::kShapeCount * fixture::kWayCount * (sizeof fixture::kBlendLimits / sizeof *fixture::kBlendLimits);
  std::vector<std::string> lines((end - begin) * rows);
  std::vector<float> selected;
  int row = 0;
    for (int shape = 0; shape < fixture::kShapeCount; shape++) {
      const fixture::Shape& s = fixture::kShapes[shape];
      const std::vector<fixture::Read> all = fixture::reads(shape);
      for (int way = 0; way < fixture::kWayCount; way++)
        for (const unsigned limit : fixture::kBlendLimits) {
          std::vector<std::vector<Tap>> prepared(fixture::kReads);
          std::vector<float> places;
          for (int i = 0; i < fixture::kReads; i++) {
            prepared[i] = taps_of(s, all[i], limit, way & 1, modes_of(way, false), RIGHT, fixture::kBetween);
            for (const Tap& tap : prepared[i])
              for (int k = 0; k < 4; k++) places.insert(places.end(), {float(tap.level), float(tap.x[k]), float(tap.y[k]), float(tap.weight[k])});
          }
          const auto place_digest = fixture::digest(places);
          for (int format = begin; format < end; format++) {
            const int number = format * rows + row;
            std::vector<float> values(fixture::kReads * 4);
            for (int i = 0; i < fixture::kReads; i++) {
              std::vector<Tap> taps = prepared[i];
              std::vector<Tap> from;
              misplace(taps, from, fault);
              if (fault == ADDRESSES_SWAPPED) from = taps_of(s, all[i], limit, way & 1, modes_of(way, true), RIGHT, fixture::kBetween); // the same samples, but other texels
              std::vector<Texels> texels(taps.size());
              for (int c = 0; c < 4; c++) {
                for (size_t t = 0; t < taps.size(); t++)
                  for (int k = 0; k < 4; k++) {
                    const bool outside = from[t].x[k] == kBorder || from[t].y[k] == kBorder;
                    texels[t].raw[k] = outside ? border_of(format, c) : fixture::raw_texel(format, from[t].level, from[t].x[k], from[t].y[k], s.form == fixture::PLANES ? i % 2 : 0, c);
                  }
                values[4 * i + c] = bits<float>(blended(format, c, taps, texels, fault));
              }
            }
            char line[256];
            std::snprintf(line, sizeof line, "%d %s/%s/%s/%s/%u %016llx %016llx\n", number, fixture::kFormats[format], s.name, way & 1 ? "linear" : "point", fixture::kWays[way / 2].name, limit, fixture::digest(values), place_digest);
            lines[number - begin * rows] = line;
            if (number == only) selected = values;
          }
          row++;
        }
    }
  for (size_t i = 0; i < lines.size(); i++) {
    if (i + begin * rows == size_t(only))
      for (size_t j = 0; j < selected.size(); j++)
        printf("%08x%c", bits<uint32_t>(selected[j]), j % 4 == 3 ? '\n' : ' ');
    fputs(lines[i].c_str(), stdout);
  }
  return 0;
}

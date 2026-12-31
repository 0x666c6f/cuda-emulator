// What mip_gather.cu asks a GB10, and reference.cpp works out: one texture and 512 reads a line. No CUDA in here.
#pragma once
#include <stdio.h>

#include <string>
#include <vector>

namespace mip_gather {
constexpr int kReads = 512;
struct Line {
  const char* group; // what the line is for
  bool mipmap, flag; // a mipmapped array or a plain one, and whether it is made with cudaArrayTextureGather
  int w, h, levels, channels;
  bool number;                     // FP32, or else 32-bit unsigned integers
  int component;                   // of tex2Dgather
  bool linear, between, wrap;      // the filters between texels and between levels, and the address mode wrap in place of clamp
  float bias, low, high;           // mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp
  int first, last;                 // the levels of a resource view, or -1 for none
};
inline std::vector<Line> lines() {
  std::vector<Line> all;
  const Line plain = {"array", false, true, 64, 48, 1, 4, false, 0, false, false, false, 0, 0, 0, -1, -1};
  const int sizes[][3] = {{64, 48, 6}, {33, 7, 5}, {5, 64, 4}, {16, 16, 5}, {2, 3, 2}};
  // The same reads of a plain array, of an array with one level, and of one with several: the first two are known from ../texture and ../texture_gather.
  for (const auto& size : sizes)
    for (int wrap = 0; wrap < 2; wrap++)
      for (int kind = 0; kind < 3; kind++) {
        Line l = plain;
        const char* const names[] = {"array", "one level", "levels"};
        l.group = names[kind], l.mipmap = kind > 0, l.w = size[0], l.h = size[1], l.levels = kind == 2 ? size[2] : 1, l.wrap = wrap, l.high = 99;
        all.push_back(l);
      }
  // Which level: everything that moves the level of another read.
  Line levels = plain;
  levels.group = "level", levels.mipmap = true, levels.levels = 6, levels.high = 99;
  const float moves[][3] = {{0, 0, 99}, {1, 0, 99}, {2.5f, 0, 99}, {-1, 0, 99}, {0, 1, 99}, {0, 1.5f, 99}, {0, 3, 3}, {0, 0, 0}, {4, 2, 4}};
  for (const auto& move : moves)
    for (int linear = 0; linear < 2; linear++)
      for (int between = 0; between < 2; between++) {
        Line l = levels;
        l.number = true, l.linear = linear, l.between = between, l.bias = move[0], l.low = move[1], l.high = move[2];
        all.push_back(l);
      }
  // A view that starts at a later level, alone and with limits.
  for (int first = 0; first < 4; first++)
    for (const int last : {first, 5})
      for (const float low : {0.0f, 1.0f}) {
        Line l = levels;
        l.group = "view", l.first = first, l.last = last, l.low = low;
        all.push_back(l);
      }
  // Which channel, on the first level and through a view.
  for (const int channels : {1, 2, 4})
    for (int component = 0; component < 4; component++)
      for (int number = 0; number < 2; number++)
        for (const int first : {-1, 1}) {
          Line l = levels;
          l.group = "channel", l.channels = channels, l.component = component, l.number = number, l.first = first, l.last = first < 0 ? -1 : 5;
          all.push_back(l);
        }
  // Without the flag. CUDA wants it, and says nothing of what happens else.
  for (int kind = 0; kind < 2; kind++) {
    Line l = levels;
    l.group = "no flag", l.flag = false, l.mipmap = kind, l.levels = kind ? 6 : 1;
    all.push_back(l);
  }
  return all;
}
inline int side(int n, int level) { return n >> level ? n >> level : 1; }
/* The value of a texel tells its level, channel and place, exactly in FP32 too. 0 is none of them. */
inline unsigned code(int level, int channel, int x, int y) { return ((unsigned)level << 14 | (unsigned)channel << 12 | (unsigned)y << 6 | (unsigned)x) + 1; }
/* The places of a line, in shares of a side: from half a side before the texture to half a side after it. Lines with the same sides have the same ones. */
inline std::vector<float> places(const Line& l) {
  unsigned state = 1u + (unsigned)l.w * 131u + (unsigned)l.h;
  std::vector<float> all(2 * kReads);
  for (float& v : all) state = state * 1664525u + 1013904223u, v = (float)((int)(state >> 8 & 0xFFFFFF) - 0x400000) * (1.0f / 0x800000);
  return all;
}
/* A line of the output. Its fields after the name:
 *   made     the errors of the array, of the view's or plain texture object, 0 if there is none; without an object the line ends here
 *   levels   a bit for each level that a word names, and the same for the channels
 *   none     how many of the 2,048 words are 0
 *   odd      how many words are neither 0 nor the value of a texel of this array
 *   digest   of all words, in the order x, y, z, w */
inline void print(int number, const Line& l, int array_error, int object_error, const std::vector<unsigned>& words) {
  printf("%d %s/%dx%d/levels%d/%s%d/%s/%s-%s/%s/bias%g/limits%g-%g/", number, std::string(l.group).c_str(), l.w, l.h, l.levels, l.number ? "f32x" : "u32x", l.channels, l.flag ? "flag" : "none",
         l.linear ? "linear" : "point", l.between ? "linear" : "point", l.wrap ? "wrap" : "clamp", l.bias, l.low, l.high);
  if (l.first < 0) printf("whole/component%d made=%d,%d", l.component, array_error, object_error);
  else printf("view%d-%d/component%d made=%d,%d", l.first, l.last, l.component, array_error, object_error);
  if (words.empty()) {
    printf("\n");
    return;
  }
  unsigned levels = 0, channels = 0, none = 0, odd = 0;
  unsigned long long digest = 14695981039346656037ull;
  for (const unsigned word : words) {
    for (int b = 0; b < 32; b += 8) digest = (digest ^ (word >> b & 255)) * 1099511628211ull;
    const unsigned v = word - 1;
    const int level = (int)(v >> 14), channel = (int)(v >> 12 & 3), y = (int)(v >> 6 & 63), x = (int)(v & 63);
    if (!word) none++;
    else if (v >> 17 || level >= l.levels || channel >= l.channels || x >= side(l.w, level) || y >= side(l.h, level)) odd++;
    else levels |= 1u << level, channels |= 1u << channel;
  }
  printf(" levels=%x channels=%x none=%u odd=%u digest=%016llx\n", levels, channels, none, odd, digest);
}
} // namespace mip_gather

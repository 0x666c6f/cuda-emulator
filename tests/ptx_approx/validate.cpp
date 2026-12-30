// SPDX-License-Identifier: Apache-2.0
// Stand-alone checks of the data layout, native-call projections, lane
// permutations and recompiled wrong programs. No emulator header here.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

using U = uint32_t;
constexpr U rows = 1u << 20;
constexpr U columns = 37;
static void require(bool valid, const char* message) {
  if (!valid) {
    fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}
static FILE* open_file(const char* path, const char* mode) {
  FILE* f = fopen(path, mode);
  require(f != nullptr, path);
  return f;
}
static U rotate(U w) { return (w >> 16) | (w << 16); }
static U halfword[4][65536];

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  FILE* src = open_file(argv[1], "rb");
  FILE* mutated = argc == 3 ? open_file(argv[2], "rb") : nullptr;
  FILE* keep = open_file("keep.raw", "wb");
  FILE* flush = open_file("flush.raw", "wb");
  U diff[columns] = {};
  U near = 0, at_limit = 0, refined = 0;
  for (U i = 0; i < rows; ++i) {
    U v[columns];
    require(fread(v, sizeof(U), columns, src) == columns, "short input");
    // Match the native calls compiled by nvcc with and without -ftz=true.
    for (U ftz : {0u, 1u}) {
      const U select[] = {v[ftz], v[3+ftz], v[2], v[5], v[2], v[5],
                          v[17+ftz], v[35+ftz], v[8+ftz], v[10], v[13+ftz]};
      require(fwrite(select, sizeof(U), 11, ftz ? flush : keep) == 11, "short projection");
    }
    for (int j = 0; j < 4; ++j) {
      const U word = v[27+2*j];
      require(word == v[28+2*j], "paired and two scalar instructions differ");
      if (i < 65536) halfword[j][i] = word & 65535u;
      else {
        const U other = ((i * 40503u + 0x97e3u) ^ (i >> 16)) & 65535u;
        require(word == (halfword[j][i & 65535u] | (halfword[j][other] << 16)), "lane coupling");
      }
    }
    require(!v[22] && !v[24], "low word of coarse double output is nonzero");
    refined += v[23] != v[25] || v[26] != 0;
    near += v[35] != v[17];
    at_limit += v[19] != v[17];
    if (!mutated) continue;
    U w[columns];
    require(fread(w, sizeof(U), columns, mutated) == columns, "short fault input");
    for (U j = 0; j < columns; ++j) {
      U expected = v[j];
      if (j == 2) expected = v[1];  // turns read as radians
      if (j == 16) expected = v[15];  // subnormals retained
      if (j == 19) expected = v[17];  // omit range scaling
      if (j == 25 || j == 26) expected = v[j-2];  // omit FP64 refinement
      if (j >= 28 && j <= 34 && (j % 2 == 0)) expected = rotate(v[j]);
      require(w[j] == expected, "wrong or unexpected corruption");
      diff[j] += w[j] != v[j];
    }
  }
  require(fgetc(src) == EOF && !fclose(src) && !fclose(keep) && !fclose(flush), "record count");
  require(refined && near && at_limit, "undiscriminating input");
  printf("native control differs in %u fast divides, %u full-range changes, %u refined doubles\n",
         near, at_limit, refined);
  if (mutated) {
    require(fgetc(mutated) == EOF && !fclose(mutated), "fault record count");
    for (U j : {2u, 16u, 19u, 25u, 26u, 28u, 30u, 32u, 34u}) {
      require(diff[j] != 0, "inactive fault");
      printf("fault column %u changed %u words\n", j, diff[j]);
    }
  }
}

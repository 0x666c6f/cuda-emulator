// The words of corner.cu by the rule of a GB10, worked out from places in space. Nothing of the emulator is in here.   reference [FAULT]
#include <stdio.h>
#include <stdlib.h>

#include "corner.h"
using namespace corner;
enum Fault { NONE, LEFT_OUT, WEIGHT_LOST, ALL_TO_OPPOSITE, REST_TO_NEIGHBOR, FACE_REPEATS, FAULTS };

/* Of each face the axis that it lies across, and the axes of x and y with their signs: +x, -x, +y, -y, +z, -z as in CUDA. */
struct Frame {
  int across, sign, x, x_sign, y, y_sign;
};
constexpr Frame kFrames[] = {{0, 1, 2, -1, 1, -1}, {0, -1, 2, 1, 1, -1}, {1, 1, 0, 1, 2, 1}, {1, -1, 0, 1, 2, -1}, {2, 1, 0, 1, 1, -1}, {2, -1, 0, -1, 1, -1}};
struct Tap {
  int face, x, y, weight;
  bool counts; // for NaN and infinities
};
/* The texel that lies one beyond the edge of a face, on the face that begins there. In 1/8: the face is from -8 to 8, and a middle is an odd number. */
static Tap beyond(int face, int x, int y) {
  const Frame& f = kFrames[face];
  int at[3];
  at[f.across] = f.sign * kSide, at[f.x] = f.x_sign * (2 * x + 1 - kSide), at[f.y] = f.y_sign * (2 * y + 1 - kSide);
  const int over = x < 0 || x >= kSide ? f.x : f.y; // this coordinate is 9 or -9: here the next face lies, and the texel is half a step down on it
  if (abs(at[over]) > kSide) at[over] = at[over] < 0 ? -kSide : kSide, at[f.across] = f.sign * (kSide - 1);
  else return {face, x, y, 0, false};
  for (int next = 0; next < 6; next++) {
    const Frame& g = kFrames[next];
    if (g.across == over && g.sign * kSide == at[over]) return {next, (g.x_sign * at[g.x] + kSide - 1) / 2, (g.y_sign * at[g.y] + kSide - 1) / 2, 0, false};
  }
  abort();
}
/* The four texels around a direction. All coordinates of corner.h are exact enough for 1/256 of a texel to be rounded in one way, a tie up. */
static void taps(const Direction& d, int fault, Tap out[4]) {
  int face = 0;
  for (int i = 0; i < 3; i++)
    if (fabsf(d.at[i]) == 1) face = 2 * i + (d.at[i] < 0);
  const Frame& f = kFrames[face];
  const auto place = [](double s) { return int(floor(floor(ldexp((s + 1) / 2, 21)) / (1 << 21) * kSide * 256 - 128 + 0.5)); };
  const int px = place(f.x_sign * double(d.at[f.x])), py = place(f.y_sign * double(d.at[f.y]));
  const int x = px >> 8, y = py >> 8, kx = px & 255, ky = py & 255;
  // The weight goes to the columns, then from each to the rows. A tie between rows goes to the upper one on the left, to the lower one on the right.
  const int left = 256 - kx, low_left = (left * ky + 127) >> 8, low_right = (kx * ky + 128) >> 8;
  const int weight[4] = {left - low_left, kx - low_right, low_left, low_right};
  int missing = -1;
  for (int i = 0; i < 4; i++) {
    const int a = x + (i & 1), b = y + (i >> 1);
    if ((a < 0 || a >= kSide) && (b < 0 || b >= kSide)) {
      missing = i, out[i] = {0, 0, 0, 0, false};
      continue;
    }
    out[i] = beyond(face, a, b);
    if (fault == FACE_REPEATS) out[i] = {face, a < 0 ? 0 : a >= kSide ? kSide - 1 : a, b < 0 ? 0 : b >= kSide ? kSide - 1 : b, 0, false};
    out[i].weight = weight[i], out[i].counts = (!(i & 1) || kx) && (!(i >> 1) || ky);
  }
  if (missing < 0) return;
  // Only three faces meet. Each of the three texels gets a third of the fourth weight, and what is left over goes to the opposite one. All three count now.
  const int third = (weight[missing] + 1) / 3;
  for (int i = 0; i < 4; i++) {
    if (i == missing) continue;
    const bool opposite = i == 3 - missing, neighbor = i == (missing ^ 1);
    int more = opposite ? weight[missing] - 2 * third : third;
    if (fault == WEIGHT_LOST) more = 0;
    if (fault == ALL_TO_OPPOSITE) more = opposite ? weight[missing] : 0;
    if (fault == REST_TO_NEIGHBOR) more = neighbor ? weight[missing] - 2 * third : third;
    out[i].weight += more;
    if (fault != LEFT_OUT) out[i].counts = true;
  }
}
static uint32_t blend(const Tap t[4], int marked, int channel, bool half) {
  bool nan = false, plus = false, minus = false;
  int64_t sum = 0; // in 1/256
  for (int i = 0; i < 4; i++) {
    if (!t[i].counts) continue;
    const uint32_t v = texel(marked, t[i].face, t[i].x, t[i].y, channel);
    if ((v & 0x7F800000u) == 0x7F800000u) {
      (v & 0x7FFFFFu ? nan : v >> 31 ? minus : plus) = true;
      continue;
    }
    float number;
    memcpy(&number, &v, 4);
    sum += int64_t(number) * t[i].weight;
  }
  if (nan || (plus && minus)) return half ? 0x7FFFE000u : 0x7FFFFFFFu;
  if (plus || minus) return plus ? 0x7F800000u : 0xFF800000u;
  if (half) // eleven digits, a tie away from zero
    for (int cut = 1; sum >> 11; cut++)
      if (sum >> cut < 2048) {
        int64_t kept = (sum + (int64_t(1) << (cut - 1))) >> cut;
        sum = kept << cut;
        break;
      }
  const float result = float(sum) / 256;
  uint32_t bits;
  memcpy(&bits, &result, 4);
  return bits;
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : NONE;
  if (fault < 0 || fault >= FAULTS) return 9;
  const std::vector<Direction> all = directions();
  for (const bool half : {false, true})
    for (int marked = 0; marked < 6; marked++)
      for (size_t i = 0; i < all.size(); i++) {
        Tap t[4];
        taps(all[i], fault, t);
        printf("%s %d %d", half ? "fp16" : "fp32", marked, int(i));
        for (int c = 0; c < 4; c++) printf(" %08x", blend(t, marked, c, half));
        printf("\n");
      }
  return 0;
}

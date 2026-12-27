// SPDX-License-Identifier: Apache-2.0
// The slots of Sparkplug's batched mixer test (crates/sparkplug-cuda/tests/batch.rs) and what the mixer's equations make of
// them, in FP64. No code of a kernel or of the emulator, and no threads or blocks.
//   expected write CASE BATCH ALONE   the inputs in the format of k09_gdp/launch.cpp: one launch, and one a slot.
//                                     On stdout: how far each wrong answer is from the right one
//   expected answers CASE             every expected number, on stdout
//   expected judge CASE BATCH ALONE   what launch.cpp left, against the right answer and each wrong one
// CASE is twice the shape's number, plus one under factor commit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using std::vector;
using Bytes = vector<uint8_t>;
using Real = vector<double>;
const size_t H = 24, K = 128, V = 64, N = 3, D = 3072;
const size_t Q = H * K, KS = Q * N, CH = Q + KS + H * N * V, OUT = H * V, WIDTH = CH + OUT;
const size_t SIZE = V * K, STATE = H * SIZE * 4, STRIDE = STATE + CH * 6, VOFF = 4 + N * K, RECORD = VOFF + N * V + K;
// FP32 against FP64, relative to the largest value of a vector. For a read, which may be the small sum of large terms, relative
// to the largest sum of its terms' sizes; for a decay exp(-t), whose relative error is t's absolute one, (4 + t) / 2^22.
const double BOUND = 2e-6;
const size_t SHAPES[][3] = {{2, 3, 4}, {3, 2, 4}, {5, 3, 4}, {8, 1, 4}, {8, 3, 4}, {9, 2, 4}, {16, 2, 4},  // slots, rows, ring entries
                            {4, 3, 9}, {3, 4, 9}, {4, 5, 9}, {3, 6, 9}, {2, 7, 9}, {3, 8, 9}};
// Right, and the answers to expect of four faults: slot 0's control block for all, the u of slot e from row e on, a chain
// of records that does not stop at a full state, and outputs of slot e from row e on, with the blocks in either order.
enum Model { RIGHT, CONTROL, U_ROWS, GRID, OUT_UP, OUT_DOWN, MODELS };
const char* const NAMES[] = {"right", "control", "u_rows", "grid", "out_up", "out_down"};

[[noreturn]] void fail(const std::string& what) { fprintf(stderr, "expected: %s\n", what.c_str()); exit(1); }

uint16_t bf16(float x) {  // to nearest, a tie to even
  uint32_t b;
  memcpy(&b, &x, 4);
  return (uint16_t)((b + 0x7FFF + (b >> 16 & 1)) >> 16);
}
double wide(uint16_t h) {
  const uint32_t b = (uint32_t)h << 16;
  float x;
  memcpy(&x, &b, 4);
  return x;
}
float noise(uint64_t i) { return (float)((i * 2654435761u >> 7) % 20001) / 10000.0f - 1.0f; }
vector<uint16_t> many(size_t n, size_t seed, float s, float bias) {
  vector<uint16_t> v(n);
  for (size_t i = 0; i < n; i++) v[i] = bf16(bias + s * noise(i + seed));
  return v;
}

struct Inputs {
  size_t slots, rows, ring;
  bool factor;
  vector<uint16_t> beta = many((H + H * N) * D, 3, 0.05f, 0), conv = many(CH * 4, 5, 0.5f, 0), decay = many(2 * H, 11, 0.5f, 0),
                   norm = many(OUT, 13, 0.1f, 1), u, x;
  vector<Bytes> before;  // a slot's ring
  explicit Inputs(size_t number) : slots(SHAPES[number / 2][0]), rows(SHAPES[number / 2][1]), ring(SHAPES[number / 2][2]), factor(number % 2) {
    u = many(slots * rows * WIDTH, 1, 1, 0);
    x = many(slots * rows * D, 2, 0.5f, 0);
    for (size_t e = 0; e < slots; e++) {
      before.emplace_back(ring * STRIDE);
      for (size_t n = 0; n < ring; n++) {
        const size_t entry = e * ring + n;
        vector<float> s(STATE / 4);
        for (size_t i = 0; i < s.size(); i++) s[i] = 0.1f * noise(i + 31 * entry);
        memcpy(&before[e][n * STRIDE], s.data(), STATE);
        memcpy(&before[e][n * STRIDE + STATE], many(CH * 3, 17 * entry, 1, 0).data(), CH * 6);
      }
    }
  }
  size_t base(size_t e) const { return e * 3 % ring; }
  size_t commit(size_t e) const { return (ring - 2) * (e + 1) % (ring - 1); }
  size_t position(size_t e) const { return 62 + e * 5 % 7; }
};

struct Part { size_t at; Real values; double scale; };  // FP32 numbers in a ring, from byte `at` on, and what errors are relative to
struct Window { size_t at; uint16_t values[3]; };
struct Slot { vector<Part> parts; vector<Window> windows; Real reads, out, scales; };  // [rows][H][V], [rows][H][V], [rows][H]
struct Answer { vector<Slot> slots; Real out; };     // out as it lies in memory, NaN where nothing is written

double sigmoid(double x) { return 1 / (1 + exp(-x)); }
double silu(double x) { return x * sigmoid(x); }
double unit(const double* v, size_t n, double mean, double eps) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) sum += v[i] * v[i];
  return 1 / sqrt(sum / mean + eps);
}

double largest(const double* v, size_t n) {
  double most = 0;
  for (size_t i = 0; i < n; i++) most = std::max(most, fabs(v[i]));
  return most;
}

Slot solve(const Inputs& in, size_t e, Model model) {
  const size_t from = model == CONTROL ? 0 : e, base = in.base(from), position = in.position(from), rows = in.rows;
  size_t chain = 0;
  while (in.factor && chain < in.commit(from) && (model == GRID || (position - chain) % 64)) chain++;
  const Bytes& ring = in.before[e];
  const auto entry = [&](size_t n) { return n % in.ring * STRIDE; };
  Slot slot;
  // The convolution's inputs, oldest first: the window's three, then the rows'.
  Real raw(rows * CH);
  for (size_t c = 0; c < CH; c++) {
    vector<uint16_t> t(3 + rows);
    memcpy(t.data(), &ring[entry(base) + STATE + c * 6], 6);
    for (size_t r = 0; r < rows; r++) {
      t[3 + r] = in.u[((model == U_ROWS ? e : e * rows) + r) * WIDTH + c];
      double sum = 0;
      for (size_t i = 0; i < 4; i++) sum += wide(t[r + i]) * wide(in.conv[c * 4 + i]);
      raw[r * CH + c] = silu(sum);
      slot.windows.push_back({entry(base + 1 + r) + STATE + c * 6, {t[r + 1], t[r + 2], t[r + 3]}});
    }
  }
  slot.reads.resize(rows * OUT);
  slot.out.resize(rows * OUT);
  for (size_t h = 0; h < H; h++) {
    const auto stored = [&](size_t n) {
      vector<float> v(SIZE);
      memcpy(v.data(), &ring[entry(n) + h * SIZE * 4], SIZE * 4);
      return Real(v.begin(), v.end());
    };
    Real s = stored(base + in.ring - chain);
    const auto update = [&](const double* k, const double* v) {
      for (size_t a = 0; a < V; a++)
        for (size_t b = 0; b < K; b++) s[a * K + b] += v[a] * k[b];
    };
    for (size_t back = chain; back-- > 0;) {  // a record: k of each update, v of each, the decay
      const Real f = stored(base + in.ring - back);
      for (double& value : s) value *= f[N * (K + V)];
      for (size_t j = 0; j < N; j++) update(&f[j * K], &f[N * K + j * V]);
    }
    for (size_t r = 0; r < rows; r++) {
      const uint16_t *x = &in.x[(e * rows + r) * D], *u = &in.u[((model == U_ROWS ? e : e * rows) + r) * WIDTH];
      const auto gate = [&](size_t row) {
        double sum = 0;
        for (size_t i = 0; i < D; i++) sum += wide(in.beta[row * D + i]) * wide(x[i]);
        return sum;
      };
      const double decay = exp(-exp(wide(in.decay[h])) * log1p(exp(gate(h) + wide(in.decay[H + h]))));
      Real ks(N * K), vs(N * V);
      for (double& value : s) value *= decay;
      for (size_t j = 0; j < N; j++) {
        const double *k = &raw[r * CH + Q + (h * N + j) * K], *v = &raw[r * CH + Q + KS + (h * N + j) * V];
        const double scale = unit(k, K, 1, 1e-6), step = sigmoid(gate(H + h * N + j));
        for (size_t b = 0; b < K; b++) ks[j * K + b] = k[b] * scale;
        for (size_t a = 0; a < V; a++) {
          double held = 0;
          for (size_t b = 0; b < K; b++) held += s[a * K + b] * ks[j * K + b];
          vs[j * V + a] = (v[a] - held) * step;
        }
        update(&ks[j * K], &vs[j * V]);
      }
      const double *q = &raw[r * CH + h * K], scale = unit(q, K, 1, 1e-6) / sqrt((double)K);
      double* y = &slot.reads[r * OUT + h * V];
      double terms = 0;
      for (size_t a = 0; a < V; a++) {
        double read = 0, sizes = 0;
        for (size_t b = 0; b < K; b++) {
          const double term = s[a * K + b] * (q[b] * scale);
          read += term;
          sizes += fabs(term);
        }
        const double open = silu(wide(u[CH + h * V + a]));
        y[a] = read * open;
        terms = std::max(terms, sizes * fabs(open));
      }
      slot.scales.push_back(terms);
      const double rms = unit(y, V, V, 1e-5);
      for (size_t a = 0; a < V; a++) slot.out[r * OUT + h * V + a] = y[a] * rms * wide(in.norm[h * V + a]);
      const size_t at = entry(base + 1 + r) + h * SIZE * 4;
      if (!in.factor || r == 0 || (position + r + 1) % 64 == 0) {
        slot.parts.push_back({at, s, largest(s.data(), SIZE)});
      } else {
        slot.parts.push_back({at, ks, largest(ks.data(), N * K)});
        slot.parts.push_back({at + N * K * 4, vs, largest(vs.data(), N * V)});
        slot.parts.push_back({at + N * (K + V) * 4, {decay}, decay * (4 - log(decay)) / (1 << 22) / BOUND});
      }
    }
  }
  return slot;
}

Answer answer(const Inputs& in, Model model) {
  Answer all;
  for (size_t e = 0; e < in.slots; e++) all.slots.push_back(solve(in, e, model));
  all.out.assign(in.slots * in.rows * OUT, NAN);
  const bool down = model == OUT_DOWN;
  for (size_t n = 0; n < in.slots; n++) {  // where slots overlap, the last block stays
    const size_t e = down ? in.slots - 1 - n : n, first = model == OUT_UP || down ? e : e * in.rows;
    std::copy(all.slots[e].out.begin(), all.slots[e].out.end(), all.out.begin() + first * OUT);
  }
  return all;
}

/// The largest difference relative to `scale`.
template <class T>
double off(const T* got, const double* want, size_t n, double scale) {
  double most = 0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite((double)got[i])) return INFINITY;
    most = std::max(most, fabs(got[i] - want[i]));
  }
  return most / scale;
}

struct Left { uint32_t status, room, kept, said; vector<uint32_t> flags; Bytes out, records; vector<Bytes> rings; };

Left read(FILE* f, size_t slots) {
  Left left;
  const auto word = [&] {
    uint32_t v;
    if (fread(&v, 4, 1, f) != 1) fail("the output ends early");
    return v;
  };
  const auto sized = [&] {
    Bytes b(word());
    if (fread(b.data(), 1, b.size(), f) != b.size()) fail("the output ends early");
    return b;
  };
  left.status = word(); left.room = word(); left.kept = word();
  left.said = sized().size();
  for (size_t e = 0; e < slots; e++) left.flags.push_back(word());
  left.out = sized(); left.records = sized();
  for (size_t e = 0; e < slots; e++) left.rings.push_back(sized());
  return left;
}

/// What a run left against an answer: how far its FP32 numbers are, outputs that no rounding within the bound gives,
/// conv windows that differ, and slots with any other byte changed.
void judge(const char* run, const char* name, const Inputs& in, const Answer& want, const Left& got) {
  double far = 0;
  size_t outputs = 0, windows = 0, other = 0;
  const auto order = [](uint16_t h) { return h & 0x8000 ? -(h & 0x7FFF) : h & 0x7FFF; };
  const uint16_t* out = (const uint16_t*)got.out.data();
  for (size_t at = 0; at < want.out.size(); at += V) {
    const double d = BOUND * largest(&want.out[at], V);
    for (size_t a = 0; a < V; a++) {
      const double w = want.out[at + a];
      const int seen = order(out[at + a]);
      outputs += std::isnan(w) ? out[at + a] != 0x7777 : seen < order(bf16((float)(w - d))) || seen > order(bf16((float)(w + d)));
    }
  }
  Bytes records = got.records;
  for (size_t e = 0; e < in.slots; e++) {
    const Slot& slot = want.slots[e];
    Bytes ring = got.rings[e];
    const auto take = [&](Bytes& from, size_t at, const double* values, size_t n, double scale, const uint8_t* original) {
      vector<float> seen(n);
      memcpy(seen.data(), &from[at], n * 4);
      memcpy(&from[at], original, n * 4);  // so that the rest compares as a whole
      far = std::max(far, off(seen.data(), values, n, scale));
    };
    for (const Part& p : slot.parts) take(ring, p.at, p.values.data(), p.values.size(), p.scale, &in.before[e][p.at]);
    for (const Window& w : slot.windows) {
      windows += memcmp(&ring[w.at], w.values, 6) != 0;
      memcpy(&ring[w.at], &in.before[e][w.at], 6);
    }
    const Bytes fill(V * 4, 0x77);
    for (size_t r = 0; r < in.rows; r++)
      for (size_t h = 0; h < H; h++)
        take(records, (((e * H + h) * in.rows + r) * RECORD + VOFF) * 4, &slot.reads[r * OUT + h * V], V, slot.scales[r * H + h], fill.data());
    other += ring != in.before[e];
  }
  other += std::any_of(records.begin(), records.end(), [](uint8_t b) { return b != 0x77; });
  printf("%s %s %.3e %zu %zu %zu\n", run, name, far, outputs, windows, other);
}

void put(FILE* f, const void* from, size_t bytes) {
  if (fwrite(from, 1, bytes, f) != bytes) fail("cannot write");
}
void sized(FILE* f, const void* from, size_t bytes) {
  const uint32_t n = bytes;
  put(f, &n, 4);
  put(f, from, bytes);
}
void write(FILE* f, const Inputs& in, size_t first, size_t slots) {
  const uint32_t none = 99, rows = in.rows, count = slots, seed = slots == 1 ? 101 + first : 1;  // other lane orders alone
  const uint32_t head[] = {H, K, V, N, D, rows * count, rows, in.factor, 0, 0, seed, none, none, 0, count};
  put(f, head, sizeof head);
  const size_t n = rows * slots;
  const Bytes fill(n * H * RECORD * 4, 0x77);
  sized(f, &in.u[first * rows * WIDTH], n * WIDTH * 2);
  sized(f, &in.x[first * rows * D], n * D * 2);
  sized(f, fill.data(), n * OUT * 2);
  for (const auto* v : {&in.beta, &in.conv, &in.decay, &in.norm}) sized(f, v->data(), v->size() * 2);
  sized(f, fill.data(), fill.size());
  for (size_t e = first; e < first + slots; e++) {
    const uint32_t slot[] = {uint32_t(in.position(e)), uint32_t(in.base(e)), uint32_t(in.commit(e)), uint32_t(in.ring), STRIDE};
    put(f, slot, sizeof slot);
    sized(f, in.before[e].data(), in.before[e].size());
  }
}

FILE* open(const char* name, const char* mode) {
  FILE* f = fopen(name, mode);
  if (!f) fail(name);
  return f;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  const size_t number = argc > 2 ? strtoul(argv[2], nullptr, 10) : 99;
  if (number >= 2 * std::size(SHAPES) || (mode != "answers" && argc != 5)) fail("see the top of expected.cpp");
  const Inputs in(number);
  vector<Answer> answers;
  for (int m = 0; m < MODELS; m++) answers.push_back(answer(in, (Model)m));
  if (mode == "answers") {
    const auto numbers = [](const Real& v) {
      const vector<float> f(v.begin(), v.end());
      put(stdout, f.data(), f.size() * 4);
    };
    for (const Answer& a : answers) {
      numbers(a.out);
      for (const Slot& s : a.slots) {
        numbers(s.reads);
        for (const Part& p : s.parts) { put(stdout, &p.at, 8); numbers(p.values); }
        for (const Window& w : s.windows) { put(stdout, &w.at, 8); put(stdout, w.values, 6); }
      }
    }
  } else if (mode == "write") {
    FILE *batch = open(argv[3], "wb"), *alone = open(argv[4], "wb");
    const uint32_t one = 1, slots = in.slots;
    put(batch, &one, 4);
    write(batch, in, 0, slots);
    put(alone, &slots, 4);
    for (size_t e = 0; e < slots; e++) write(alone, in, e, 1);
    if (fclose(batch) || fclose(alone)) fail("cannot write");
    for (int m = 1; m < MODELS; m++) {  // the farthest read of any head and row, and outputs that are not the right ones
      double far = 0;
      size_t outputs = 0;
      for (size_t e = 0; e < slots; e++) {
        const Real& right = answers[0].slots[e].reads;
        for (size_t at = 0; at < in.rows * OUT; at += V)
          far = std::max(far, off(&answers[m].slots[e].reads[at], &right[at], V, largest(&right[at], V)));
      }
      for (size_t i = 0; i < answers[0].out.size(); i++) outputs += !(bf16((float)answers[m].out[i]) == bf16((float)answers[0].out[i]));
      printf("%s %.3e %zu\n", NAMES[m], far, outputs);
    }
  } else if (mode == "judge") {
    FILE *f = open(argv[3], "rb"), *g = open(argv[4], "rb");
    const Left batch = read(f, in.slots);
    Left alone = read(g, 1);
    for (size_t e = 1; e < in.slots; e++) {
      const Left next = read(g, 1);
      alone.status |= next.status; alone.room |= next.room; alone.kept &= next.kept; alone.said += next.said;
      alone.flags.push_back(next.flags[0]);
      alone.out.insert(alone.out.end(), next.out.begin(), next.out.end());
      alone.records.insert(alone.records.end(), next.records.begin(), next.records.end());
      alone.rings.push_back(next.rings[0]);
    }
    if (fgetc(f) != EOF || fgetc(g) != EOF) fail("output left over");
    for (const Left* l : {&batch, (const Left*)&alone}) {
      const bool flags = std::any_of(l->flags.begin(), l->flags.end(), [](uint32_t v) { return v; });
      if (l->status || l->room || !l->kept || l->said || flags) fail("a status, a message, a flag, or a changed guard or input");
      if (l->out.size() != in.slots * in.rows * OUT * 2 || l->records.size() != in.slots * in.rows * H * RECORD * 4) fail("sizes");
    }
    printf("same %d %d %d\n", batch.out == alone.out, batch.records == alone.records, batch.rings == alone.rings);
    for (int m = 0; m < MODELS; m++) {
      judge("batch", NAMES[m], in, answers[m], batch);
      judge("alone", NAMES[m], in, answers[m], alone);
    }
  } else {
    fail("see the top of expected.cpp");
  }
}

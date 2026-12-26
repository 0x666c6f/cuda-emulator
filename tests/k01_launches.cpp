/* k01_launches.cpp — Sparkplug's k01_embed.cu for the CPU: the trunk's lookups of a prompt, pass by pass, and
 * then the one of its last token, which the control block names. k01_launches.py builds and runs it.
 *
 *   k01_launches INPUTS OUTPUT D VOCAB PROMPT GUARD FILL ROWS...   (ROWS: one number a launch, the last without ids)
 *
 * INPUTS is the table, the ids of the prompt and two control blocks. Before each launch `streams` and its guards
 * are filled; OUTPUT gets all of it after each launch. */
#include <fstream>
#include <iterator>
#include <string>

#include <cuda_emu.h> /* the adapter's */

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

#include K01_SOURCE

static int fail(const std::string& what) {
  fprintf(stderr, "k01_launches: %s\n", what.c_str());
  return 3;
}

int main(int argc, char** argv) {
  if (argc < 10) return fail("arguments");
  const uint32_t d = atoi(argv[3]), vocab = atoi(argv[4]), prompt = atoi(argv[5]), guard = atoi(argv[6]), row = 6 * d;
  std::vector<uint32_t> launches;
  uint32_t all = 0, most = 0;
  for (int i = 8; i < argc; i++) {
    launches.push_back(atoi(argv[i]));
    all += launches.back();
    most = max(most, launches.back());
  }
  std::ifstream in(argv[1], std::ios::binary);
  const std::string given((std::istreambuf_iterator<char>(in)), {});
  const size_t table_bytes = 2ull * d * vocab, ids_bytes = 4ull * prompt;
  if (all != prompt || given.size() != table_bytes + ids_bytes + 2 * sizeof(SpkStepCtl)) return fail("the inputs have the wrong size");

  /* 16-byte aligned, as the launcher requires. */
  std::vector<uint4> table(table_bytes / 16), out((2ull * guard + (size_t)most * row) / 16);
  std::vector<SpkStepCtl> ctl(2);
  memcpy(table.data(), given.data(), table_bytes);
  memcpy((void*)ctl.data(), given.data() + table_bytes + ids_bytes, 2 * sizeof(SpkStepCtl));
  static thread_local uint8_t shared[4096]; /* the kernel has none: room for the emulator's guard */
  emu::shared_region(shared, sizeof shared);

  SpkRt* rt = emu::runtime(1);
  std::ofstream captured(argv[2], std::ios::binary);
  uint32_t start = 0;
  for (size_t i = 0; i < launches.size(); i++) {
    const uint32_t rows = launches[i];
    const bool prefill = i + 1 < launches.size();
    /* The engine stages the ids of a pass and the one after them, for the drafter. */
    std::vector<uint32_t> ids(prefill ? rows + 1 : 0);
    memcpy(ids.data(), given.data() + table_bytes + 4ull * start, 4 * ids.size());
    const std::vector<uint32_t> before = ids;
    memset((void*)out.data(), atoi(argv[7]), out.size() * 16);
    SpkEmbedGatherArgs a = {};
    a.ctl = ctl.data();
    a.ids = prefill ? ids.data() : nullptr;
    a.table.dev = table.data();
    a.table.bytes = table_bytes;
    a.table.format = SPK_FMT_RAW_BF16;
    a.table.n = vocab;
    a.table.k = a.d_model = d;
    a.streams = (uint8_t*)out.data() + guard;
    a.rows = rows;
    const SpkStatus status = spk_k_embed_gather(rt, &a);
    if (status != SPK_OK || rt->err[0]) return fail("status " + std::to_string(status) + ": " + rt->err);
    if (ids != before || memcmp(table.data(), given.data(), table_bytes) != 0 ||
        memcmp(ctl.data(), given.data() + table_bytes + ids_bytes, 2 * sizeof(SpkStepCtl)) != 0)
      return fail("an input changed");
    captured.write((const char*)out.data(), out.size() * 16);
    start += rows;
  }
  captured.close();
  return captured ? 0 : fail("cannot write the output");
}

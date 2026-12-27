/* m2_glue_records.cpp — Sparkplug's step_graph_ffi.cu (spk_sg_begin / spk_sg_end) on the CPU emulator:
 * the 27-case x 6-step eager matrix of crates/sparkplug-cuda/tests/m2_glue.rs (126 begins, 180 ends,
 * 306 ordered calls, 738 published records, 4 ring-wrap cases), ABI table check, malformed-argument
 * refusal checks, and per-call pre/post canary guard and untouched-extent verification.
 *
 *   m2_glue_records OUTPUT FILL
 *
 * FILL (0..255) fills every allocation and its 512-byte pre/post canary guard bands before each case.
 * OUTPUT receives a little-endian binary stream of the 32-byte file header, 306 ordered per-call frames,
 * and 27 end-of-case ring trailers. m2_glue_records.py builds, runs and compares it. */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <api.h>
#include <cuda_emu.h> /* the adapter's */

#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif

#include STEP_GRAPH_FFI_SOURCE

namespace harness {

constexpr uint32_t kMagic = 0x4D324752u; /* "M2GR" */
constexpr uint32_t kVersion = 1u;
constexpr uint32_t kSlots = 16u;
constexpr uint32_t kRing = 64u;
constexpr uint32_t kSteps = 6u;
constexpr size_t kGuard = 512u; /* multiple of 64; keeps payload 8-byte aligned */

constexpr uint32_t kExpectedAbiLen = 25u;
constexpr uint64_t kExpectedAbi[kExpectedAbiLen] = {
    48ull, 0ull, 8ull, 16ull, 24ull, 32ull, 36ull, 40ull, 44ull,
    128ull, 0ull, 8ull, 16ull, 24ull, 28ull, 32ull, 36ull, 40ull,
    72ull, 76ull, 80ull, 84ull, 88ull, 120ull, 124ull,
};

struct CaseSpec {
  uint32_t batch;
  uint32_t k;
  uint32_t verify;
  uint32_t n;
};

constexpr CaseSpec kCases[27] = {
    {1u, 0u, 0u, 1u},  {1u, 1u, 0u, 1u},  {1u, 2u, 0u, 1u},  {2u, 2u, 0u, 1u},  {2u, 2u, 0u, 2u},
    {1u, 0u, 1u, 1u},  {1u, 1u, 1u, 1u},  {1u, 2u, 1u, 1u},  {2u, 2u, 1u, 1u},  {2u, 2u, 1u, 2u},
    {1u, 0u, 2u, 1u},  {1u, 1u, 2u, 1u},  {1u, 2u, 2u, 1u},  {2u, 2u, 2u, 1u},  {2u, 2u, 2u, 2u},
    {4u, 0u, 0u, 3u},  {4u, 0u, 0u, 4u},  {8u, 0u, 0u, 5u},  {8u, 0u, 0u, 8u},  {8u, 0u, 0u, 9u},
    {8u, 0u, 0u, 11u}, {8u, 0u, 0u, 16u}, {16u, 1u, 1u, 5u}, {16u, 1u, 1u, 8u}, {16u, 1u, 1u, 9u},
    {16u, 1u, 1u, 11u}, {16u, 1u, 1u, 16u},
};

struct GuardedBuf {
  std::vector<uint64_t> words;
  size_t payload_bytes = 0u;

  void init(size_t bytes, uint8_t fill) {
    payload_bytes = bytes;
    const size_t total = 2u * kGuard + bytes;
    words.assign((total + 7u) / 8u, 0ull);
    std::memset(words.data(), fill, total);
  }

  uint8_t* raw() { return reinterpret_cast<uint8_t*>(words.data()); }
  const uint8_t* raw() const { return reinterpret_cast<const uint8_t*>(words.data()); }
  uint8_t* data() { return raw() + kGuard; }
  const uint8_t* data() const { return raw() + kGuard; }

  bool guards_intact(uint8_t fill) const {
    const uint8_t* p = raw();
    for (size_t i = 0u; i < kGuard; i++) {
      if (p[i] != fill) return false;
      if (p[kGuard + payload_bytes + i] != fill) return false;
    }
    return true;
  }

  bool tail_intact(size_t from_offset, uint8_t fill) const {
    const uint8_t* p = data();
    for (size_t i = from_offset; i < payload_bytes; i++) {
      if (p[i] != fill) return false;
    }
    return true;
  }
};

void push_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }

void push_u32(std::vector<uint8_t>& out, uint32_t v) {
  for (uint32_t i = 0u; i < 4u; i++) out.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
}

void push_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (uint32_t i = 0u; i < 8u; i++) out.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
}

void push_bytes(std::vector<uint8_t>& out, const void* ptr, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(ptr);
  out.insert(out.end(), p, p + n);
}

void patch_u32(std::vector<uint8_t>& out, size_t offset, uint32_t v) {
  for (uint32_t i = 0u; i < 4u; i++) out[offset + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
}

uint8_t ptr_tag(const SpkBatchView* p, const SpkBatchView* expected_bv) {
  if (p == nullptr) return 0u;
  if (p == expected_bv) return 1u;
  return 2u;
}

SpkStepCtl ctl_of(uint32_t e, uint32_t slot) {
  SpkStepCtl c = {};
  c.top_p = 1.0f;
  c.slot_id = slot;
  c.position = 1000ull + 17ull * e;
  c.context_len = c.position;
  c.ring_base = e % 4u;
  c.commit_row = e % 3u;
  c.k_drafts = e % 3u;
  c.rows = 1u + c.k_drafts;
  c.flags_in = 0x10u * e;
  for (uint32_t i = 0u; i < 8u; i++) {
    c.window_ids[i] = 100u * (e + 1u) + i;
    c.next_drafts[i] = SPK_NO_DRAFT;
  }
  return c;
}

void host_step_body(SpkStepCtl& c, uint32_t b, uint32_t step) {
  c.n_emit = 1u + (b + step) % 3u;
  c.n_acc = c.n_emit - 1u;
  for (uint32_t i = 0u; i < c.n_emit; i++) c.emit_ids[i] = 5000u + 10u * b + i + 100u * step;
  c.window_ids[0] = c.emit_ids[c.n_emit - 1u];
  c.position += c.n_emit;
  c.context_len = c.position;
  c.commit_row = c.n_acc;
  c.ring_base = (c.ring_base + 1u + c.n_acc) % 4u;
  c.active_routes = 6u + b;
  const uint32_t drafts[8] = {
      700u + b, (b % 2u == 0u) ? (701u + b) : SPK_NO_DRAFT, 702u, 703u, 704u, 705u, 706u, 707u,
  };
  for (uint32_t i = 0u; i < 8u; i++) c.next_drafts[i] = drafts[i];
  c.flags_out = ((b + step) % 5u == 4u) ? SPK_CTL_STOP_HIT : 0u;
}

bool check_abi_table() {
  if (spk_m2_abi_table_len != kExpectedAbiLen) return false;
  for (uint32_t i = 0u; i < kExpectedAbiLen; i++) {
    if (spk_m2_abi_table[i] != kExpectedAbi[i]) return false;
  }
  return true;
}

uint32_t check_refusals(SpkRt* rt, uint8_t fill) {
  GuardedBuf work_buf, entry_buf, batch_buf, staging_buf;
  work_buf.init(SPK_SG_MAX_ENTRIES * sizeof(SpkStepCtl), fill);
  entry_buf.init(SPK_SG_MAX_ENTRIES * sizeof(SpkSlotView), fill);
  batch_buf.init(sizeof(SpkBatchView), fill);
  staging_buf.init(SPK_SG_RING_OFFSET + kRing * sizeof(SpkSgRecord), fill);

  const std::vector<uint8_t> work_snap(work_buf.raw(), work_buf.raw() + 2u * kGuard + work_buf.payload_bytes);
  const std::vector<uint8_t> entry_snap(entry_buf.raw(), entry_buf.raw() + 2u * kGuard + entry_buf.payload_bytes);
  const std::vector<uint8_t> batch_snap(batch_buf.raw(), batch_buf.raw() + 2u * kGuard + batch_buf.payload_bytes);
  const std::vector<uint8_t> staging_snap(staging_buf.raw(), staging_buf.raw() + 2u * kGuard + staging_buf.payload_bytes);

  auto unchanged = [&]() -> bool {
    return std::memcmp(work_buf.raw(), work_snap.data(), work_snap.size()) == 0 &&
           std::memcmp(entry_buf.raw(), entry_snap.data(), entry_snap.size()) == 0 &&
           std::memcmp(batch_buf.raw(), batch_snap.data(), batch_snap.size()) == 0 &&
           std::memcmp(staging_buf.raw(), staging_snap.data(), staging_snap.size()) == 0;
  };

  SpkSgArgs good = {};
  good.ctls = reinterpret_cast<SpkStepCtl*>(work_buf.data());
  good.batch = reinterpret_cast<SpkBatchView*>(batch_buf.data());
  good.entry_slots = reinterpret_cast<SpkSlotView*>(entry_buf.data());
  good.staging = reinterpret_cast<SpkStagingView*>(staging_buf.data());
  good.entries = 2u;
  good.k = 2u;
  good.verify = 2u;
  good.flags = 0u;

  uint32_t passed = 0u;
  auto expect_invalid = [&](SpkStatus st, bool expect_err) {
    if (st == SPK_E_INVALID && (!expect_err || rt->err[0] != '\0') && unchanged()) passed++;
    rt->err[0] = '\0';
  };

  expect_invalid(spk_sg_begin(nullptr, &good), false);
  expect_invalid(spk_sg_begin(rt, nullptr), true);
  {
    SpkSgArgs a = good;
    a.ctls = nullptr;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.entries = 0u;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.entries = 17u;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.k = 8u;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.verify = 8u;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.batch = nullptr;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.entry_slots = nullptr;
    expect_invalid(spk_sg_begin(rt, &a), true);
  }

  expect_invalid(spk_sg_end(nullptr, &good), false);
  expect_invalid(spk_sg_end(rt, nullptr), true);
  {
    SpkSgArgs a = good;
    a.batch = nullptr;
    expect_invalid(spk_sg_end(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.ctls = nullptr;
    expect_invalid(spk_sg_end(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.entries = 0u;
    expect_invalid(spk_sg_end(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.entries = 17u;
    expect_invalid(spk_sg_end(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.k = 8u;
    expect_invalid(spk_sg_end(rt, &a), true);
  }
  {
    SpkSgArgs a = good;
    a.verify = 8u;
    expect_invalid(spk_sg_end(rt, &a), true);
  }

  return passed;
}

int fail(const std::string& what) {
  std::fprintf(stderr, "m2_glue_records: %s\n", what.c_str());
  return 3;
}

}  // namespace harness

int main(int argc, char** argv) {
  using namespace harness;
  if (argc != 3) return fail("usage: m2_glue_records OUTPUT FILL");

  char* endptr = nullptr;
  const unsigned long fill_ul = std::strtoul(argv[2], &endptr, 0);
  if (!endptr || *endptr != '\0' || fill_ul > 255ul) return fail("FILL must be an integer in 0..255");
  const uint8_t fill = static_cast<uint8_t>(fill_ul);

  emu::require_build();
  static thread_local uint8_t shared[4096]; /* no dynamic shared memory: room for the emulator's guard */
  emu::shared_region(shared, sizeof shared);

  SpkRt* rt = emu::runtime(1);
  rt->err[0] = '\0';

  const uint32_t abi_ok = check_abi_table() ? 1u : 0u;
  const uint32_t refusals_ok = check_refusals(rt, fill);

  std::vector<uint8_t> out;
  out.reserve(3u << 20);
  /* 32-byte file header; total_begins, total_ends and total_records are patched at completion. */
  push_u32(out, kMagic);
  push_u32(out, kVersion);
  push_u32(out, abi_ok);
  push_u32(out, refusals_ok);
  push_u32(out, 27u);
  push_u32(out, 0u);
  push_u32(out, 0u);
  push_u32(out, 0u);

  uint32_t call_index = 0u;
  uint32_t total_begins = 0u;
  uint32_t total_ends = 0u;
  uint32_t total_records = 0u;

  for (uint32_t ci = 0u; ci < 27u; ci++) {
    const CaseSpec cs = kCases[ci];
    const bool batched = cs.batch > 1u;
    const uint32_t used_batch = batched ? cs.n : 0u;

    GuardedBuf work_buf, entry_buf, batch_buf, slot_buf, bv_buf, staging_buf;
    work_buf.init(SPK_SG_MAX_ENTRIES * sizeof(SpkStepCtl), fill);
    entry_buf.init(SPK_SG_MAX_ENTRIES * sizeof(SpkSlotView), fill);
    batch_buf.init(SPK_MAX_BATCH * sizeof(SpkStepCtl), fill);
    slot_buf.init(kSlots * sizeof(SpkSlotView), fill);
    bv_buf.init(sizeof(SpkBatchView), fill);
    staging_buf.init(SPK_SG_RING_OFFSET + kRing * sizeof(SpkSgRecord), fill);

    /* Populate slot table once per case. */
    for (uint32_t s = 0u; s < kSlots; s++) {
      SpkSlotView sv = {};
      sv.ring = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000ull * (static_cast<uint64_t>(s) + 1ull)));
      sv.ring_entries = 4u;
      std::memcpy(slot_buf.data() + static_cast<size_t>(s) * sizeof(SpkSlotView), &sv, sizeof(SpkSlotView));
    }
    const std::vector<uint8_t> init_slot_table(slot_buf.data(), slot_buf.data() + slot_buf.payload_bytes);

    /* Populate staging view header [0..64) and zero gap [64..128); leave ring [128..) at fill. */
    std::memset(staging_buf.data(), 0, SPK_SG_RING_OFFSET);
    uint8_t* const ring_bytes = staging_buf.data() + SPK_SG_RING_OFFSET;
    SpkStagingView sv_init = {};
    sv_init.host = ring_bytes;
    sv_init.dev = ring_bytes;
    sv_init.bytes = static_cast<uint64_t>(kRing) * sizeof(SpkSgRecord);
    sv_init.write_seq = 0ull;
    sv_init.read_seq = 0ull;
    sv_init.record_bytes = static_cast<uint32_t>(sizeof(SpkSgRecord));
    sv_init.records = kRing;
    std::memcpy(staging_buf.data(), &sv_init, sizeof(SpkStagingView));
    const std::vector<uint8_t> init_staging_head(staging_buf.data(), staging_buf.data() + SPK_SG_RING_OFFSET);

    /* Populate batch view and initial control blocks. */
    std::vector<uint32_t> slot_ids(cs.n);
    for (uint32_t e = 0u; e < cs.n; e++) slot_ids[e] = (7u * e + 3u) % kSlots;

    SpkBatchView bv_init = {};
    bv_init.ctls = reinterpret_cast<SpkStepCtl*>(batch_buf.data());
    bv_init.slot_table = reinterpret_cast<const SpkSlotView*>(slot_buf.data());
    bv_init.staging = reinterpret_cast<SpkStagingView*>(staging_buf.data());
    if (batched) {
      bv_init.batch_size = cs.n;
      bv_init.graph_batch = cs.batch;
      bv_init.k_drafts = cs.k;
      bv_init.flags = 0u;
      for (uint32_t e = 0u; e < cs.n; e++) bv_init.slot_ids[e] = slot_ids[e];
      std::memcpy(bv_buf.data(), &bv_init, sizeof(SpkBatchView));
      for (uint32_t e = 0u; e < cs.n; e++) {
        const SpkStepCtl c = ctl_of(e, slot_ids[e]);
        std::memcpy(batch_buf.data() + static_cast<size_t>(e) * sizeof(SpkStepCtl), &c, sizeof(SpkStepCtl));
      }
    } else {
      bv_init.batch_size = 1u;
      bv_init.graph_batch = 1u;
      bv_init.k_drafts = 0u;
      bv_init.flags = 0u;
      bv_init.slot_ids[0] = 0u;
      std::memcpy(bv_buf.data(), &bv_init, sizeof(SpkBatchView));

      SpkStepCtl c0 = ctl_of(0u, slot_ids[0]);
      c0.batch = nullptr;
      c0.batch_index = 0u;
      c0.flags_in &= ~SPK_CTL_IN_PADDING;
      std::memcpy(work_buf.data(), &c0, sizeof(SpkStepCtl));
      std::memcpy(entry_buf.data(), slot_buf.data() + static_cast<size_t>(c0.slot_id) * sizeof(SpkSlotView), sizeof(SpkSlotView));
    }
    const std::vector<uint8_t> init_bv(bv_buf.data(), bv_buf.data() + sizeof(SpkBatchView));
    const SpkBatchView* const expected_bv = reinterpret_cast<const SpkBatchView*>(bv_buf.data());

    SpkSgArgs base_args = {};
    base_args.ctls = reinterpret_cast<SpkStepCtl*>(work_buf.data());
    base_args.batch = batched ? reinterpret_cast<SpkBatchView*>(bv_buf.data()) : nullptr;
    base_args.entry_slots = reinterpret_cast<SpkSlotView*>(entry_buf.data());
    base_args.staging = reinterpret_cast<SpkStagingView*>(staging_buf.data());
    base_args.entries = cs.batch;
    base_args.k = cs.k;
    base_args.verify = cs.verify;
    base_args.flags = SPK_SG_ADVANCE | SPK_SG_PUBLISH;

    auto read_bv_flags = [&]() -> uint32_t {
      uint32_t f = 0u;
      std::memcpy(&f, bv_buf.data() + offsetof(SpkBatchView, flags), sizeof(uint32_t));
      return f;
    };

    auto read_write_seq = [&]() -> uint64_t {
      uint64_t s = 0ull;
      std::memcpy(&s, staging_buf.data() + offsetof(SpkStagingView, write_seq), sizeof(uint64_t));
      return s;
    };

    auto check_guards = [&](uint32_t kind, uint64_t cur_wseq, uint64_t prev_wseq,
                            const std::vector<uint8_t>* pre_batch_ctls,
                            const std::vector<uint8_t>* pre_bv,
                            const std::vector<uint8_t>* pre_staging) -> uint32_t {
      uint32_t mask = 0u;
      if (!work_buf.guards_intact(fill) || !work_buf.tail_intact(static_cast<size_t>(cs.batch) * sizeof(SpkStepCtl), fill))
        mask |= (1u << 0);
      if (!entry_buf.guards_intact(fill) || !entry_buf.tail_intact(static_cast<size_t>(cs.batch) * sizeof(SpkSlotView), fill))
        mask |= (1u << 1);
      if (!batch_buf.guards_intact(fill) || !batch_buf.tail_intact(static_cast<size_t>(used_batch) * sizeof(SpkStepCtl), fill))
        mask |= (1u << 2);
      if (!slot_buf.guards_intact(fill) || std::memcmp(slot_buf.data(), init_slot_table.data(), init_slot_table.size()) != 0)
        mask |= (1u << 3);

      const size_t foff = offsetof(SpkBatchView, flags);
      bool bv_bad = !bv_buf.guards_intact(fill) ||
                    std::memcmp(bv_buf.data(), init_bv.data(), foff) != 0 ||
                    std::memcmp(bv_buf.data() + foff + 4u, init_bv.data() + foff + 4u, sizeof(SpkBatchView) - (foff + 4u)) != 0;
      if (!batched && std::memcmp(bv_buf.data() + foff, init_bv.data() + foff, 4u) != 0) bv_bad = true;
      if (bv_bad) mask |= (1u << 4);

      const size_t woff = offsetof(SpkStagingView, write_seq);
      bool sv_bad = !staging_buf.guards_intact(fill) ||
                    std::memcmp(staging_buf.data(), init_staging_head.data(), woff) != 0 ||
                    std::memcmp(staging_buf.data() + woff + 8u, init_staging_head.data() + woff + 8u, SPK_SG_RING_OFFSET - (woff + 8u)) != 0;
      if (cur_wseq < kRing) {
        const size_t unwritten_off = SPK_SG_RING_OFFSET + static_cast<size_t>(cur_wseq) * sizeof(SpkSgRecord);
        if (!staging_buf.tail_intact(unwritten_off, fill)) sv_bad = true;
      }
      if (sv_bad) mask |= (1u << 5);

      if (kind == 0u) {
        if (std::memcmp(batch_buf.data(), pre_batch_ctls->data(), batch_buf.payload_bytes) != 0 ||
            std::memcmp(bv_buf.data(), pre_bv->data(), bv_buf.payload_bytes) != 0 ||
            std::memcmp(staging_buf.data(), pre_staging->data(), staging_buf.payload_bytes) != 0) {
          mask |= (1u << 6);
        }
      } else {
        if (cur_wseq < prev_wseq || (cur_wseq - prev_wseq) > kRing) mask |= (1u << 7);
      }
      return mask;
    };

    auto emit_call = [&](uint32_t step, uint32_t launch, uint32_t kind, uint64_t prev_wseq, uint64_t cur_wseq, uint32_t gmask) {
      uint32_t n_new = 0u;
      if (kind == 1u && (gmask & (1u << 7)) == 0u) n_new = static_cast<uint32_t>(cur_wseq - prev_wseq);

      push_u32(out, call_index);
      push_u32(out, ci);
      push_u32(out, step);
      push_u32(out, launch);
      push_u32(out, kind);
      push_u32(out, cs.batch);
      push_u32(out, cs.n);
      push_u32(out, batched ? read_bv_flags() : 0u);
      push_u64(out, cur_wseq);
      push_u32(out, gmask);
      push_u32(out, n_new);

      for (uint32_t b = 0u; b < cs.batch; b++) {
        SpkStepCtl c = {};
        std::memcpy(&c, work_buf.data() + static_cast<size_t>(b) * sizeof(SpkStepCtl), sizeof(SpkStepCtl));
        push_u8(out, ptr_tag(c.batch, expected_bv));
      }
      for (uint32_t e = 0u; e < used_batch; e++) {
        SpkStepCtl c = {};
        std::memcpy(&c, batch_buf.data() + static_cast<size_t>(e) * sizeof(SpkStepCtl), sizeof(SpkStepCtl));
        push_u8(out, ptr_tag(c.batch, expected_bv));
      }
      for (uint32_t b = 0u; b < cs.batch; b++) {
        SpkStepCtl c = {};
        std::memcpy(&c, work_buf.data() + static_cast<size_t>(b) * sizeof(SpkStepCtl), sizeof(SpkStepCtl));
        c.batch = nullptr;
        push_bytes(out, &c, sizeof(SpkStepCtl));
      }
      push_bytes(out, entry_buf.data(), static_cast<size_t>(cs.batch) * sizeof(SpkSlotView));
      for (uint32_t e = 0u; e < used_batch; e++) {
        SpkStepCtl c = {};
        std::memcpy(&c, batch_buf.data() + static_cast<size_t>(e) * sizeof(SpkStepCtl), sizeof(SpkStepCtl));
        c.batch = nullptr;
        push_bytes(out, &c, sizeof(SpkStepCtl));
      }
      for (uint32_t i = 0u; i < n_new; i++) {
        const uint64_t seq = prev_wseq + i;
        const size_t slot_off = static_cast<size_t>(seq % kRing) * sizeof(SpkSgRecord);
        push_bytes(out, ring_bytes + slot_off, sizeof(SpkSgRecord));
      }
      total_records += n_new;
      call_index++;
    };

    const uint32_t launches = (cs.n + cs.batch - 1u) / cs.batch;
    uint64_t prev_wseq = 0ull;

    for (uint32_t step = 0u; step < kSteps; step++) {
      for (uint32_t launch = 0u; launch < launches; launch++) {
        if (batched) {
          const std::vector<uint8_t> pre_batch(batch_buf.data(), batch_buf.data() + batch_buf.payload_bytes);
          const std::vector<uint8_t> pre_bv(bv_buf.data(), bv_buf.data() + bv_buf.payload_bytes);
          const std::vector<uint8_t> pre_staging(staging_buf.data(), staging_buf.data() + staging_buf.payload_bytes);

          SpkSgArgs begin_args = base_args;
          begin_args.flags = 0u;
          const SpkStatus st = spk_sg_begin(rt, &begin_args);
          if (st != SPK_OK || rt->err[0] != '\0')
            return fail("spk_sg_begin failed: status " + std::to_string(st) + ": " + rt->err);
          total_begins++;
          const uint64_t cur_wseq = read_write_seq();
          const uint32_t gmask = check_guards(0u, cur_wseq, prev_wseq, &pre_batch, &pre_bv, &pre_staging);
          emit_call(step, launch, 0u, prev_wseq, cur_wseq, gmask);
        }

        for (uint32_t b = 0u; b < cs.batch; b++) {
          SpkStepCtl c = {};
          std::memcpy(&c, work_buf.data() + static_cast<size_t>(b) * sizeof(SpkStepCtl), sizeof(SpkStepCtl));
          host_step_body(c, b, step);
          std::memcpy(work_buf.data() + static_cast<size_t>(b) * sizeof(SpkStepCtl), &c, sizeof(SpkStepCtl));
        }

        const SpkStatus st = spk_sg_end(rt, &base_args);
        if (st != SPK_OK || rt->err[0] != '\0')
          return fail("spk_sg_end failed: status " + std::to_string(st) + ": " + rt->err);
        total_ends++;
        const uint64_t cur_wseq = read_write_seq();
        const uint32_t gmask = check_guards(1u, cur_wseq, prev_wseq, nullptr, nullptr, nullptr);
        emit_call(step, launch, 1u, prev_wseq, cur_wseq, gmask);
        if ((gmask & (1u << 7)) == 0u) prev_wseq = cur_wseq;
      }
    }

    /* End-of-case ring trailer: captures final written ring slots (all 64 on ring-wrap cases). */
    const uint64_t final_wseq = read_write_seq();
    const uint32_t ring_written = final_wseq < kRing ? static_cast<uint32_t>(final_wseq) : kRing;
    const uint32_t final_gmask = check_guards(1u, final_wseq, prev_wseq, nullptr, nullptr, nullptr);
    push_u32(out, ci);
    push_u32(out, batched ? read_bv_flags() : 0u);
    push_u32(out, ring_written);
    push_u32(out, final_gmask);
    push_u64(out, final_wseq);
    push_bytes(out, ring_bytes, static_cast<size_t>(ring_written) * sizeof(SpkSgRecord));
  }

  patch_u32(out, 20u, total_begins);
  patch_u32(out, 24u, total_ends);
  patch_u32(out, 28u, total_records);

  std::ofstream captured(argv[1], std::ios::binary);
  captured.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  captured.close();
  return captured ? 0 : fail("cannot write output file");
}

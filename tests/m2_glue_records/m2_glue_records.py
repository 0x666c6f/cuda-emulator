#!/usr/bin/env python3
"""Run Sparkplug's M2 step-graph glue (spk_sg_begin / spk_sg_end) on the CPU emulator.

  m2_glue_records.py SPARKPLUG_ROOT [--falsify]
  m2_glue_records.py --check-oracle

Covers the exact 27-case x 6-step eager matrix of
  m2_glue::begin_and_end_on_the_device_write_what_the_cpu_definition_writes
(crates/sparkplug-cuda/tests/m2_glue.rs): 126 spk_sg_begin calls, 180 spk_sg_end calls,
306 ordered per-call output frames, 738 published SpkSgRecords (4 ring-wrap cases over a
64-record ring), ABI table verification, 17 malformed-argument refusal checks, and 512-byte
pre/post canary guard and untouched-extent checks on every allocation after every call.

Two runs, which differ in what memory holds before each case (0xEE and 0x11), are compared
against independent expected bytes computed from the CPU definition (src/step_graph/glue.rs),
whose SHA-256 digests are frozen literals below. --falsify compiles and runs 12 mutated copies
of step_graph_ffi.cu (shifted fields, missing end writes, ring wrap off-by-one, padding
scatter, and pre/post guard overruns) and verifies each fails closed at the predicted call.

Not covered here: captured CUDA graph replay, CudaBackend, GPU execution, timing or coverage credit.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from frozen_byte_compare import MATCH, MISMATCH, compare  # noqa: E402

KERNEL = "crates/sparkplug-cuda/kernels/step_graph_ffi.cu"

# Pinned Sparkplug sources at commit eff3b1e192c37b7dc3b488ab34ab483c58a8927a.
SOURCES = {
    KERNEL: "dc9de6901417dd44092c774c5e7f6ef1480b9a307823a0992e51408c1f5f0a2d",
    "crates/sparkplug-cuda/include/sparkplug_m2.h": "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    "crates/sparkplug-cuda/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "crates/sparkplug-cuda/tests/m2_glue.rs": "5570e92b43e666819b5cbc90926c9b52920606cfe48e03c9a282660ac1b88353",
    "crates/sparkplug-cuda/src/step_graph/glue.rs": "e0c8b501f014013804dad631c688219af2b9c36d7c24495ff533ee5af9ec0c79",
    "crates/sparkplug-cuda/src/step_graph/control.rs": "b5cc68ca328a12d6151eb29dd1f5486e80ac6f13457143a0fea363bf999aee4c",
    "crates/sparkplug-cuda/src/step_graph/key.rs": "f95978b5a19e438afd518ffdfd69377b33737166d537c7615b35bf0157013bf2",
    "crates/sparkplug-cuda/src/step_graph/reference.rs": "76f2c903a35acce43aa69b0fc59d2825f72cba8a576a541980aa3fc58536d105",
    "crates/sparkplug-cuda/src/step_graph/ffi.rs": "525a61f0e064459685d6ac7f1ccd5615e0dd6d7a0ae54a1d495684469c2958fe",
    "crates/sparkplug-core/src/backend.rs": "58c6ab6fd4e1c79a0a4b5a52091fb340815ac2690e8be19639db9fc88c0859b6",
}

# Exact mechanical lowering applied ONLY to the ephemeral build copy of step_graph_ffi.cu:
# the pinned source uses CUDA triple-chevron syntax on two lines rather than spk_launch().
CHEVRON_LOWERINGS = (
    (
        "  k_sg_begin<<<1, 32u * a->entries, 0, spk_stream(rt)>>>(*a);",
        "  spk_launch(rt, k_sg_begin, dim3(1), dim3(32u * a->entries), 0, *a);",
    ),
    (
        "  k_sg_end<<<1, 32u * a->entries, 0, spk_stream(rt)>>>(*a);",
        "  spk_launch(rt, k_sg_end, dim3(1), dim3(32u * a->entries), 0, *a);",
    ),
)

# Constants matching sparkplug_cuda.h / sparkplug_m2.h / glue.rs.
MAGIC = 0x4D324752
VERSION = 1
SLOTS = 16
RING = 64
STEPS = 6
SPK_MAX_BATCH = 16
MAX_DRAFTS = 7
SPK_NO_DRAFT = 0xFFFFFFFF
SPK_BV_FIRST_SHIFT = 8
SPK_BV_FIRST_MASK = 0x1F
SPK_CTL_IN_PADDING = 0x80000000
SPK_CTL_STOP_HIT = 2
CTL_BYTES = 512
SLOT_BYTES = 296
REC_BYTES = 128
FILLS = (0xEE, 0x11)

# Exact 27 cases: (graph_batch, k, verify, n_slots).
CASES = (
    (1, 0, 0, 1), (1, 1, 0, 1), (1, 2, 0, 1), (2, 2, 0, 1), (2, 2, 0, 2),
    (1, 0, 1, 1), (1, 1, 1, 1), (1, 2, 1, 1), (2, 2, 1, 1), (2, 2, 1, 2),
    (1, 0, 2, 1), (1, 1, 2, 1), (1, 2, 2, 1), (2, 2, 2, 1), (2, 2, 2, 2),
    (4, 0, 0, 3), (4, 0, 0, 4), (8, 0, 0, 5), (8, 0, 0, 8), (8, 0, 0, 9),
    (8, 0, 0, 11), (8, 0, 0, 16), (16, 1, 1, 5), (16, 1, 1, 8), (16, 1, 1, 9),
    (16, 1, 1, 11), (16, 1, 1, 16),
)

# Frozen expected SHA-256 digests from the independent 27-case x 6-step CPU oracle.
FROZEN_STREAM = "b132c076514504574a979418537a0657631548019ec5c21d2cb222249b657e4b"
FROZEN_STREAM_BYTES = 2754790
FROZEN_AGGREGATES = {
    "all_records": "7c6703efac8394be5c2f5beb8a0441dbba507e222f62bf9e9d21d1b48ec156c7",
    "all_work_ctls": "32ad91aafcc0950447e0678c349563d34b18c1d4a71872cef9a682fb244fcb68",
    "all_used_batch_ctls": "cfc3cb6fca884e249a0d8c9956bebbd7f43cb42bf10a951890cf6ef2c0f1b6f8",
    "all_entry_slots": "dbe76689be2ead77e83cf7d017f08343fa37bf0e0b3a0344cf9399841d4e9d58",
}

# Per-case frozen digests: (case_stream_sha256, case_records_sha256).
FROZEN_CASES = (
    ("6c58bad7844516be301bb8c49145daf43ca2da18a18226a923e5e33d685fa265", "5bd089a14340d521d8f2eec727c9eb1f12b74cd9024617b140ef44cf273277bd"),
    ("c85e1de47db9bc044822f19d06e69c450fc909fb90753e7ec304c9a374cb634b", "98b8ab440d3a8379b68382f441d54971d726408339b4bd17c659b5d913d10289"),
    ("3defea7b13f570b4ee5c626f1c1b506c9578fd4446438505de0c9f4a01af281f", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("90d74a07c8c3f1e1dc59b9522f26fcccfc468fba440ce4209f3ce009db773b57", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("56460fd02f7e63757409921e047ff89827b31517d2e75d33b15fdf18215d08d9", "28ea61870460dfd14809d498962053d0751d37d506dc790a451b01ebf98db1dc"),
    ("3e1081eb61667a56249f8f381119c168d23fe10a991427c4d1b3538c8135ae63", "5bd089a14340d521d8f2eec727c9eb1f12b74cd9024617b140ef44cf273277bd"),
    ("05cfba67b38f9ad102b1c597bec64a6036b5b4b13643a27105c249a45e5a9a25", "98b8ab440d3a8379b68382f441d54971d726408339b4bd17c659b5d913d10289"),
    ("db6fdcd89e4f4cac87fc5f777fd877880acd72da53fa515030f70746887b75bd", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("ec36b9b65cf649be9a7e540c2b02fb75fdff2ddd29c1641404aab7d8c195f0e2", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("b203b87365e66c2803c6ea8e861126c41ff4fc81b2ee2fb7dad2ed29bc2d926b", "28ea61870460dfd14809d498962053d0751d37d506dc790a451b01ebf98db1dc"),
    ("5c362b4a4a97698fa01f3db0ae92380cfac9dbf0b2ed623b8d3e3b86de3302e8", "5bd089a14340d521d8f2eec727c9eb1f12b74cd9024617b140ef44cf273277bd"),
    ("b25b15acb3c89860fe497758d100f04fb24c40a918f93cf3b192e75991525a30", "98b8ab440d3a8379b68382f441d54971d726408339b4bd17c659b5d913d10289"),
    ("a4299070e1525beb3ec4dbee8ddfa1c666fdb10a024a4de95b39defdc152f4cb", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("bd7183c4f57c236ffc96d77a748178c37c1edf4d6d9c4a5505716d07ccc232ef", "1bc8a93dd8ae11ca2f4acafe0df22ffe04be361ee16c7fd42a288200a8c195b0"),
    ("a42d52cd3cfa3e318c0845307e6073480788acffba49214791441f6bb85cc34e", "b80fc8cb06ba2ca0764037895ce7f823ca2c32cd42d34d1278bd8424cde71ad0"),
    ("3ec2d10ec894c6a82093d32b79c82a05b1bd75adf5074603f30a8797fdd0f469", "014ecd2af5b945593aa0dbca2dec2fbaf33c1d0b144c13abe1d9318e1633a16f"),
    ("c01230b84e7e8535ef2dfe56811a414b0f891f0850f371ec09091e224ab7713c", "d15bcbf8c83ccba49b6e0f75cdaace8d4fc51846a684c4fda784efcd6636ddf9"),
    ("6f3b8b4e5d72b9847353206ad355714a7e53e6bd1ee992a0591d0b1af999c0c9", "bfb6facef84a03e842a18af339e0e58d21dba84cab474d5303d8940fd17402c6"),
    ("c208de3743febe7b94fdfe1fe084bddb82de16817f05d8c65edf2bb15b31c3e3", "5bd521ea2533790bf272e93d6f86a2a55f5cd17092d95f137adac39629a52f1f"),
    ("aeea1b75cb1772bf09e297b4955884f19dc9a96e2df6ccd72b602df6918b010c", "2975f8552e585281275509613a286137e6adca9eaf7bd6c13144a71dbce6b000"),
    ("9e3cba49cd45a238431e4c2a03421bb80f5eb7fd3da4811882de0cc95d637486", "9920934fde02920c921a4124366cab1ce2c75814753748baadefac795560cc2a"),
    ("3b64ae8d038d09d14cff09968d5596d9b3d626d6507b7587e94b123fbaf7e77c", "63dc05ba81d070aba6d7dec77eb1153308a5e99963d00d7313f855e240c2ba00"),
    ("0469013ffb5ce7821d31b8c916df37ff885e55322a6ab32af705cba0c7a4c0cd", "10bf39444ab60ffc102a58355f8556e014bd76aae3c2f4b6d508628305aa348d"),
    ("bf93b3b56393aefc480e5b27f889eb23754a4cc5b1cb994eacbfc02239c5acac", "a8780ad537772a56c994ba95b31d79b79168c4f8542a0c62d9c5fde17a098823"),
    ("34b071fb7788b89a86fdf4afcc5a5a22d22ce1b1a3421bfefe788adeef15017b", "4eb26499c8095ce8951ff4c1d4f37a784cf38e24df0c6d20b38e7b17c3453e33"),
    ("7ccf1323ec3ee42a99822b5d8da1a67186932cfbac59615f27ac3c1629819baf", "f534efb0630f2a9df8a5886c84a331da30a99e501ec644e278fd3b3047fdfa48"),
    ("fb3177458d2a79bb7cd4b2327a2f2ad6d197af27782edc2e8ab3dbf9cab5f197", "2c7adde35d75adb8dbf58404d38a4c1ea9a964051391b2d1dac242a906a84208"),
)

# Build flags of CMakeLists.txt, required by the emulator and verified by emu::require_build().
FLAGS = [
    "-std=c++17", "-O2", "-Wall", "-Wextra",
    "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off",
]

# Source-level faults on step_graph_ffi.cu:
#   name -> (old, new, first_call, first_case, first_kind, expected_guard_mask)
# first_kind: 0 = spk_sg_begin, 1 = spk_sg_end.
FAULTS = {
    "shifted_record_active_routes": (
        "    case 30: return c->active_routes;\n    case 31: return 0u;",
        "    case 30: return 0u;\n    case 31: return c->active_routes;",
        0, 0, 1, 0x00,
    ),
    "shifted_ctl_batch_index": (
        "    c->batch_index = src;",
        "    c->pad0[0] = (uint8_t)src;",
        30, 4, 0, 0x00,
    ),
    "omitted_begin_batch_ptr": (
        "    c->batch = bv;",
        "    (void)bv;",
        18, 3, 0, 0x00,
    ),
    "omitted_end_write_work_ctl": (
        "    for (uint32_t i = lane; i < kCtlWords; i += 32u) io[i] = w[i];",
        "    (void)io;",
        0, 0, 1, 0x00,
    ),
    "omitted_end_write_batch_ctl": (
        "    if (bv) {\n"
        "      uint32_t* back = (uint32_t*)(bv->ctls + (win.first + b));\n"
        "      for (uint32_t i = lane; i < kCtlWords; i += 32u) back[i] = w[i];\n"
        "    }",
        "    if (false && bv) {\n"
        "      uint32_t* back = (uint32_t*)(bv->ctls + (win.first + b));\n"
        "      for (uint32_t i = lane; i < kCtlWords; i += 32u) back[i] = w[i];\n"
        "    }",
        19, 3, 1, 0x00,
    ),
    "omitted_end_write_batch_flags": (
        "      bv->flags = (win.flags & ~((uint32_t)SPK_BV_FIRST_MASK << SPK_BV_FIRST_SHIFT)) | (next << SPK_BV_FIRST_SHIFT);",
        "      (void)next;",
        175, 19, 1, 0x00,
    ),
    "omitted_end_write_staging_seq": (
        "    if (sv) sv->write_seq = wseq + win.live;",
        "    (void)wseq;",
        0, 0, 1, 0x20,
    ),
    "omitted_end_write_publish": (
        "  SpkStagingView* sv = (a.flags & SPK_SG_PUBLISH) ? a.staging : nullptr;",
        "  SpkStagingView* sv = nullptr;",
        0, 0, 1, 0x00,
    ),
    "ring_wrap_off_by_one": (
        "      uint32_t* rec = ring + (seq % records) * (sizeof(SpkSgRecord) / 4u);",
        "      uint32_t* rec = ring + (seq % (records - 1u)) * (sizeof(SpkSgRecord) / 4u);",
        221, 20, 1, 0x00,
    ),
    "oob_padding_scatter": (
        "  if (threadIdx.x == 0u) {",
        "  if (b >= win.live && bv && win.first + b < (uint32_t)SPK_MAX_BATCH) {\n"
        "    uint32_t* bad = (uint32_t*)(bv->ctls + (win.first + b));\n"
        "    const uint32_t* src = (const uint32_t*)(a.ctls + b);\n"
        "    for (uint32_t i = lane; i < kCtlWords; i += 32u) bad[i] = src[i];\n"
        "  }\n"
        "  if (threadIdx.x == 0u) {",
        19, 3, 1, 0x04,
    ),
    "guard_overrun_work_pre_canary": (
        "  uint32_t* out = (uint32_t*)(a.ctls + b);",
        "  uint32_t* out = (uint32_t*)(a.ctls + b);\n"
        "  if (b == 0u && lane == 0u) out[-1] = 0xDEADBEEFu;",
        18, 3, 0, 0x01,
    ),
    "guard_overrun_ring_post_canary": (
        "  if (threadIdx.x == 0u) {\n"
        "    if (sv) sv->write_seq = wseq + win.live;",
        "  if (threadIdx.x == 0u) {\n"
        "    if (sv) {\n"
        "      ring[(uint64_t)records * (sizeof(SpkSgRecord) / 4u)] = 0xDEADBEEFu;\n"
        "      sv->write_seq = wseq + win.live;\n"
        "    }",
        0, 0, 1, 0x20,
    ),
}


def _make_ctl(e, slot):
    buf = bytearray(CTL_BYTES)
    pos = 1000 + 17 * e
    k_drafts = e % 3
    struct.pack_into("<QQII", buf, 0, 0, pos, 1 + k_drafts, k_drafts)
    struct.pack_into("<8I", buf, 24, *(100 * (e + 1) + i for i in range(8)))
    struct.pack_into("<fff", buf, 88, 0.0, 1.0, 0.0)
    struct.pack_into("<QIIIIQ", buf, 176, pos, e % 4, 0x10 * e, slot, 0, 0)
    struct.pack_into("<8I", buf, 296, *([SPK_NO_DRAFT] * 8))
    struct.pack_into("<I", buf, 328, e % 3)
    return buf


def _make_slot(s):
    buf = bytearray(SLOT_BYTES)
    struct.pack_into("<QQIIQQ", buf, 256, 0x100000 * (s + 1), 0, 0, 4, 0, 0)
    return bytes(buf)


def _host_step_body(buf, b, step):
    n_emit = 1 + (b + step) % 3
    n_acc = n_emit - 1
    emit_ids = list(struct.unpack_from("<8I", buf, 264))
    for i in range(n_emit):
        emit_ids[i] = 5000 + 10 * b + i + 100 * step
    pos = struct.unpack_from("<Q", buf, 8)[0] + n_emit
    ring_base = (struct.unpack_from("<I", buf, 184)[0] + 1 + n_acc) % 4
    drafts = [700 + b, (701 + b) if (b % 2 == 0) else SPK_NO_DRAFT, 702, 703, 704, 705, 706, 707]
    flags_out = SPK_CTL_STOP_HIT if ((b + step) % 5 == 4) else 0
    struct.pack_into("<Q", buf, 8, pos)
    struct.pack_into("<I", buf, 24, emit_ids[n_emit - 1])
    struct.pack_into("<Q", buf, 176, pos)
    struct.pack_into("<I", buf, 184, ring_base)
    struct.pack_into("<II", buf, 256, n_emit, n_acc)
    struct.pack_into("<8I", buf, 264, *emit_ids)
    struct.pack_into("<8I", buf, 296, *drafts)
    struct.pack_into("<II", buf, 328, n_acc, flags_out)
    struct.pack_into("<I", buf, 376, 6 + b)


def _clear_batch_ptr(buf):
    out = bytearray(buf)
    out[200:208] = b"\x00" * 8
    return bytes(out)


def _batch_window(batch_size, bv_flags, entries):
    first = min((bv_flags >> SPK_BV_FIRST_SHIFT) & SPK_BV_FIRST_MASK, SPK_MAX_BATCH - 1)
    size = min(batch_size, SPK_MAX_BATCH)
    live = min(max(0, size - first), entries)
    return first, live


def _cpu_begin(work_ctls, work_tags, entry_slots, batch_ctls, slot_table, slot_ids, bv_flags, entries, verify):
    first, live = _batch_window(len(slot_ids), bv_flags, entries)
    v = min(verify, MAX_DRAFTS)
    for b in range(entries):
        src = (first + b) if b < live else first
        ctl = bytearray(batch_ctls[src])
        k_drafts = struct.unpack_from("<I", ctl, 20)[0]
        wids = list(struct.unpack_from("<8I", ctl, 24))
        have = min(min(k_drafts, MAX_DRAFTS), v)
        for i in range(have, v):
            wids[1 + i] = wids[i]
        struct.pack_into("<II", ctl, 16, 1 + v, v)
        struct.pack_into("<8I", ctl, 24, *wids)
        flags_in = struct.unpack_from("<I", ctl, 188)[0]
        flags_in = (flags_in & ~SPK_CTL_IN_PADDING) if b < live else (flags_in | SPK_CTL_IN_PADDING)
        struct.pack_into("<I", ctl, 188, flags_in)
        struct.pack_into("<I", ctl, 196, src)
        ctl[200:208] = b"\x00" * 8
        work_ctls[b] = ctl
        work_tags[b] = 1
        entry_slots[b] = slot_table[slot_ids[src]]


def _record_bytes(ctl, seq, batch_index):
    pos = struct.unpack_from("<Q", ctl, 8)[0]
    rows = struct.unpack_from("<I", ctl, 16)[0]
    wids = list(struct.unpack_from("<8I", ctl, 24))
    ctx = struct.unpack_from("<Q", ctl, 176)[0]
    ring_base = struct.unpack_from("<I", ctl, 184)[0]
    slot_id = struct.unpack_from("<I", ctl, 192)[0]
    n_emit, n_acc = struct.unpack_from("<II", ctl, 256)
    emit_ids = list(struct.unpack_from("<8I", ctl, 264))
    commit_row, flags_out = struct.unpack_from("<II", ctl, 328)
    active_routes = struct.unpack_from("<I", ctl, 376)[0]
    buf = bytearray(REC_BYTES)
    struct.pack_into("<QQQ", buf, 0, seq, pos, ctx)
    words = [slot_id, batch_index, n_emit, n_acc] + emit_ids + [flags_out, ring_base, commit_row, rows] + wids + [active_routes, 0]
    struct.pack_into("<26I", buf, 24, *words)
    return bytes(buf)


def _cpu_end(work_ctls, work_tags, batch_ctls, batch_tags, ring, write_seq, bv_flags, batched, n_slots, entries, k):
    first, live = _batch_window(n_slots, bv_flags, entries) if batched else (0, 1)
    new_recs = []
    lim = min(k, MAX_DRAFTS)
    for b in range(live):
        ctl = work_ctls[b]
        flags_out = struct.unpack_from("<I", ctl, 332)[0]
        next_drafts = list(struct.unpack_from("<8I", ctl, 296))
        wids = list(struct.unpack_from("<8I", ctl, 24))
        nd = 0
        if (flags_out & SPK_CTL_STOP_HIT) == 0:
            while nd < lim and next_drafts[nd] != SPK_NO_DRAFT:
                nd += 1
        for i in range(nd):
            wids[1 + i] = next_drafts[i]
        struct.pack_into("<II", ctl, 16, 1 + nd, nd)
        struct.pack_into("<8I", ctl, 24, *wids)
        struct.pack_into("<8I", ctl, 296, *([SPK_NO_DRAFT] * 8))
        if batched:
            batch_ctls[first + b] = bytearray(ctl)
            batch_tags[first + b] = work_tags[b]
        seq = write_seq + b
        rec = _record_bytes(ctl, seq, (first + b) if batched else 0)
        ring[seq % RING] = rec
        new_recs.append(rec)
    write_seq += live
    if batched:
        size = min(n_slots, SPK_MAX_BATCH)
        nxt = (first + entries) if (first + entries) < size else 0
        bv_flags = (bv_flags & ~((SPK_BV_FIRST_MASK << SPK_BV_FIRST_SHIFT) & 0xFFFFFFFF)) | (nxt << SPK_BV_FIRST_SHIFT)
    return write_seq, bv_flags, new_recs


def expected():
    """Independent 27-case x 6-step CPU oracle matching src/step_graph/glue.rs."""
    stream = bytearray(struct.pack("<8I", MAGIC, VERSION, 1, 17, 27, 126, 180, 738))
    all_records = bytearray()
    all_work = bytearray()
    all_used_batch = bytearray()
    all_entry_slots = bytearray()
    case_streams = []
    case_records = []
    call_frames = []
    call_index = 0

    for ci, (batch, k, verify, n_slots) in enumerate(CASES):
        batched = batch > 1
        used_batch = n_slots if batched else 0
        slot_table = [_make_slot(s) for s in range(SLOTS)]
        slot_ids = [(7 * e + 3) % SLOTS for e in range(n_slots)]
        work_ctls = [None] * batch
        work_tags = [0] * batch
        entry_slots = [None] * batch
        batch_ctls = [None] * used_batch
        batch_tags = [0] * used_batch

        if batched:
            for e, s in enumerate(slot_ids):
                batch_ctls[e] = _make_ctl(e, s)
        else:
            c0 = _make_ctl(0, slot_ids[0])
            struct.pack_into("<I", c0, 188, struct.unpack_from("<I", c0, 188)[0] & ~SPK_CTL_IN_PADDING)
            struct.pack_into("<I", c0, 196, 0)
            c0[200:208] = b"\x00" * 8
            work_ctls[0] = c0
            entry_slots[0] = slot_table[slot_ids[0]]

        ring = [None] * RING
        write_seq = 0
        bv_flags = 0
        launches = (n_slots + batch - 1) // batch
        cstream = bytearray()
        crecs = bytearray()

        def emit_call(step, launch, kind, new_recs):
            nonlocal call_index
            hdr = struct.pack("<8IQII", call_index, ci, step, launch, kind, batch, n_slots, bv_flags if batched else 0, write_seq, 0, len(new_recs))
            frame = bytearray(hdr)
            frame.extend(bytes(work_tags))
            frame.extend(bytes(batch_tags))
            for b in range(batch):
                frame.extend(_clear_batch_ptr(work_ctls[b]))
            for b in range(batch):
                frame.extend(entry_slots[b])
            for e in range(used_batch):
                frame.extend(_clear_batch_ptr(batch_ctls[e]))
            for r in new_recs:
                frame.extend(r)
            raw_frame = bytes(frame)
            cstream.extend(raw_frame)
            call_frames.append((call_index, ci, kind, raw_frame))
            call_index += 1

        for step in range(STEPS):
            for launch in range(launches):
                if batched:
                    _cpu_begin(work_ctls, work_tags, entry_slots, batch_ctls, slot_table, slot_ids, bv_flags, batch, verify)
                    emit_call(step, launch, 0, [])
                for b in range(batch):
                    _host_step_body(work_ctls[b], b, step)
                write_seq, bv_flags, new_recs = _cpu_end(
                    work_ctls, work_tags, batch_ctls, batch_tags, ring, write_seq, bv_flags, batched, n_slots, batch, k
                )
                for r in new_recs:
                    crecs.extend(r)
                    all_records.extend(r)
                emit_call(step, launch, 1, new_recs)

        ring_written = min(write_seq, RING)
        trailer = bytearray(struct.pack("<4IQ", ci, bv_flags if batched else 0, ring_written, 0, write_seq))
        for i in range(ring_written):
            trailer.extend(ring[i])
        cstream.extend(trailer)
        stream.extend(cstream)
        case_streams.append(bytes(cstream))
        case_records.append(bytes(crecs))

        for b in range(batch):
            all_work.extend(_clear_batch_ptr(work_ctls[b]))
            all_entry_slots.extend(entry_slots[b])
        for e in range(used_batch):
            all_used_batch.extend(_clear_batch_ptr(batch_ctls[e]))

    return {
        "stream": bytes(stream),
        "case_streams": case_streams,
        "case_records": case_records,
        "call_frames": call_frames,
        "aggregates": {
            "all_records": bytes(all_records),
            "all_work_ctls": bytes(all_work),
            "all_used_batch_ctls": bytes(all_used_batch),
            "all_entry_slots": bytes(all_entry_slots),
        },
    }


def verify_oracle_pins(want):
    """Fail closed if the independent oracle deviates from any frozen SHA-256 literal."""
    if len(want["stream"]) != FROZEN_STREAM_BYTES:
        sys.exit(f"INVALID_CASE: expected stream has {len(want['stream'])} bytes, not {FROZEN_STREAM_BYTES}")
    if hashlib.sha256(want["stream"]).hexdigest() != FROZEN_STREAM:
        sys.exit("INVALID_CASE: expected stream does not match FROZEN_STREAM")
    for name, pin in FROZEN_AGGREGATES.items():
        if hashlib.sha256(want["aggregates"][name]).hexdigest() != pin:
            sys.exit(f"INVALID_CASE: aggregate {name} does not match its frozen digest")
    for ci, (stream_pin, rec_pin) in enumerate(FROZEN_CASES):
        if hashlib.sha256(want["case_streams"][ci]).hexdigest() != stream_pin:
            sys.exit(f"INVALID_CASE: case {ci} stream does not match its frozen digest")
        if hashlib.sha256(want["case_records"][ci]).hexdigest() != rec_pin:
            sys.exit(f"INVALID_CASE: case {ci} records do not match their frozen digest")


def parse_capture(data):
    """Parse one run's binary stream into file header, ordered call frames, case slices and aggregates."""
    if len(data) < 32:
        return None, "capture truncated before 32-byte file header"
    header = struct.unpack_from("<8I", data, 0)
    if header[0] != MAGIC or header[1] != VERSION:
        return None, f"unexpected header magic/version: {header[:2]}"

    pos = 32
    calls = []
    case_streams = []
    case_records = []
    all_records = bytearray()
    all_work = bytearray()
    all_used_batch = bytearray()
    all_entry_slots = bytearray()

    for ci, (batch, _, _, n_slots) in enumerate(CASES):
        batched = batch > 1
        used_batch = n_slots if batched else 0
        launches = (n_slots + batch - 1) // batch
        case_start = pos
        crecs = bytearray()
        last_work = b""
        last_slots = b""
        last_batch = b""

        for _ in range(STEPS):
            for _ in range(launches):
                kinds = (0, 1) if batched else (1,)
                for _ in kinds:
                    if pos + 48 > len(data):
                        return None, f"truncated call header in case {ci} at byte {pos}"
                    frame_start = pos
                    hdr = struct.unpack_from("<8IQII", data, pos)
                    call_idx, got_ci, _, _, kind, entries, _, _, _, gmask, n_new = hdr
                    pos += 48
                    tags_bytes = entries + used_batch
                    work_bytes = entries * CTL_BYTES
                    slot_bytes = entries * SLOT_BYTES
                    batch_bytes = used_batch * CTL_BYTES
                    rec_bytes = n_new * REC_BYTES
                    body_len = tags_bytes + work_bytes + slot_bytes + batch_bytes + rec_bytes
                    if pos + body_len > len(data):
                        return None, f"truncated call {call_idx} body in case {ci} at byte {pos}"
                    off = pos + tags_bytes
                    last_work = data[off : off + work_bytes]
                    off += work_bytes
                    last_slots = data[off : off + slot_bytes]
                    off += slot_bytes
                    last_batch = data[off : off + batch_bytes]
                    off += batch_bytes
                    new_recs = data[off : off + rec_bytes]
                    pos += body_len
                    crecs.extend(new_recs)
                    all_records.extend(new_recs)
                    calls.append((call_idx, got_ci, kind, gmask, data[frame_start:pos]))

        if pos + 24 > len(data):
            return None, f"truncated case {ci} trailer at byte {pos}"
        _, _, ring_written, _, _ = struct.unpack_from("<4IQ", data, pos)
        pos += 24
        ring_bytes = ring_written * REC_BYTES
        if pos + ring_bytes > len(data):
            return None, f"truncated case {ci} ring snapshot at byte {pos}"
        pos += ring_bytes

        case_streams.append(data[case_start:pos])
        case_records.append(bytes(crecs))
        all_work.extend(last_work)
        all_entry_slots.extend(last_slots)
        all_used_batch.extend(last_batch)

    if pos != len(data):
        return None, f"trailing {len(data) - pos} unexpected bytes at end of capture"

    return {
        "header": header,
        "calls": calls,
        "case_streams": case_streams,
        "case_records": case_records,
        "aggregates": {
            "all_records": bytes(all_records),
            "all_work_ctls": bytes(all_work),
            "all_used_batch_ctls": bytes(all_used_batch),
            "all_entry_slots": bytes(all_entry_slots),
        },
    }, None


def lower_chevrons(kernel_src):
    out = kernel_src
    for old, new in CHEVRON_LOWERINGS:
        if out.count(old) != 1:
            sys.exit(f"INVALID_CASE: chevron launch line appears {out.count(old)} times: {old}")
        out = out.replace(old, new)
    return out


def inject_fault(kernel_src, old, new):
    if kernel_src.count(old) != 1:
        sys.exit(f"INVALID_CASE: fault target appears {kernel_src.count(old)} times: {old!r}")
    return kernel_src.replace(old, new)


def build(folder, name, source, sparkplug, core_o, api_o):
    cuda = sparkplug / "crates/sparkplug-cuda"
    program = folder / name
    includes = [
        ROOT / "adapters/sparkplug",
        ROOT / "emu",
        ROOT / "emu/include",
        *(cuda / x for x in ("kernels", "shim", "include")),
    ]
    subprocess.run(
        [
            "g++", *FLAGS, *(f"-I{x}" for x in includes),
            f'-DSTEP_GRAPH_FFI_SOURCE="{source}"',
            ROOT / "tests/m2_glue_records/m2_glue_records.cpp",
            ROOT / "adapters/sparkplug/runtime.cpp",
            core_o, api_o, "-o", program,
        ],
        check=True,
    )
    return program


def capture(program, folder, fill):
    out = folder / f"captured_{fill:02x}.bin"
    out.unlink(missing_ok=True)
    subprocess.run([program, out, str(fill)], check=True)
    return out.read_bytes()


def judge(want, runs):
    """Compare two fill runs against frozen expected bytes and return (status, report, first_diff)."""
    status, report = compare(want["stream"], FROZEN_STREAM, runs[0], runs[1])
    parsed = []
    for idx, data in enumerate(runs):
        p, err = parse_capture(data)
        if err is not None:
            return MISMATCH, report + [f"run {'AB'[idx]} parse error: {err}"], None
        parsed.append(p)

    for idx, p in enumerate(parsed):
        hdr = p["header"]
        if hdr != (MAGIC, VERSION, 1, 17, 27, 126, 180, 738):
            status = max(status, MISMATCH)
            report.append(f"run {'AB'[idx]} header mismatch: {hdr}")

    for name, pin in FROZEN_AGGREGATES.items():
        st, lines = compare(want["aggregates"][name], pin, parsed[0]["aggregates"][name], parsed[1]["aggregates"][name])
        status = max(status, st)
        if st != MATCH:
            report += [f"aggregate {name}: {line}" for line in lines]

    for ci, (stream_pin, rec_pin) in enumerate(FROZEN_CASES):
        st_s, lines_s = compare(want["case_streams"][ci], stream_pin, parsed[0]["case_streams"][ci], parsed[1]["case_streams"][ci])
        st_r, lines_r = compare(want["case_records"][ci], rec_pin, parsed[0]["case_records"][ci], parsed[1]["case_records"][ci])
        status = max(status, st_s, st_r)
        if st_s != MATCH:
            report += [f"case {ci} stream: {line}" for line in lines_s]
        if st_r != MATCH:
            report += [f"case {ci} records: {line}" for line in lines_r]

    first_diff = [None, None]
    for run_idx, p in enumerate(parsed):
        for (w_call, w_case, w_kind, w_frame), (g_call, g_case, g_kind, g_mask, g_frame) in zip(want["call_frames"], p["calls"]):
            if g_frame != w_frame or g_mask != 0 or (g_call, g_case, g_kind) != (w_call, w_case, w_kind):
                first_diff[run_idx] = (w_call, w_case, w_kind, g_mask)
                break

    return status, report, first_diff


def main():
    if sys.argv[1:] == ["--check-oracle"]:
        want = expected()
        verify_oracle_pins(want)
        print(
            f"ORACLE_OK: 27 cases, 306 ordered calls, 738 records, "
            f"{len(want['stream'])} stream bytes, SHA-256 {FROZEN_STREAM}"
        )
        return 0

    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)

    sparkplug = Path(sys.argv[1]).resolve()
    want = expected()
    verify_oracle_pins(want)

    for rel, digest in SOURCES.items():
        path = sparkplug / rel
        if not path.is_file():
            sys.exit(f"INVALID_CASE: missing pinned Sparkplug file {rel}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {rel} does not match its pinned SHA-256")
    subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"],
        cwd=sparkplug,
        check=True,
    )

    base_kernel = lower_chevrons((sparkplug / KERNEL).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        core_o = folder / "core.o"
        api_o = folder / "api.o"
        subprocess.run(
            ["g++", *FLAGS, f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", "-c", ROOT / "emu/cuda_emu.cpp", "-o", core_o],
            check=True,
        )
        subprocess.run(
            ["g++", *FLAGS, f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", "-c", ROOT / "emu/api.cpp", "-o", api_o],
            check=True,
        )

        def run_variant(name, source_text):
            src = folder / f"{name}.cu"
            src.write_text(source_text, encoding="utf-8")
            program = build(folder, name, src, sparkplug, core_o, api_o)
            return judge(want, [capture(program, folder, fill) for fill in FILLS])

        status, report, first_diff = run_variant("m2_glue_records", base_kernel)
        verdict = "MATCH" if status == MATCH else "MISMATCH"
        print(
            f"m2_glue_records (27 cases, 126 begins, 180 ends, 738 records, 4 ring wraps): "
            f"{verdict} (CPU emulator bytes; GPU/graph NOT_OBSERVED)"
        )
        print("  " + "\n  ".join(report[:12]))
        if status != MATCH or len(sys.argv) == 2:
            return status

        missed = 0
        for i, (name, (old, new, exp_call, exp_case, exp_kind, exp_mask)) in enumerate(FAULTS.items()):
            mutated = inject_fault(base_kernel, old, new)
            st, rep, diff = run_variant(f"fault{i}", mutated)
            expected_loc = (exp_call, exp_case, exp_kind, exp_mask)
            right = st == MISMATCH and diff == [expected_loc, expected_loc]
            missed += not right
            print(
                f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; "
                f"predicted {expected_loc}, observed {diff}"
            )
            if not right:
                print("  " + "\n  ".join(rep[:6]))
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught at the predicted call")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())

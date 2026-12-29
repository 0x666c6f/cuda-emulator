# SPDX-License-Identifier: Apache-2.0
"""Reads the text of the emulator, and builds and runs nothing: each vote, shuffle and matrix product asks for a running lane before it reads or writes a lane's state or an operand.

    python3 -IB tests/vote_lane/source.py [ROOT]

Without that check a vote where no lane runs has no defined end. So a tree without it is told from its text, and check.cpp is not run there."""
import re
import sys
from pathlib import Path

NO_LANE = "if (!B.cur || B.cur->state != RUN) stop("
NO_BLOCK = "Fiber* f = B.cur; if (!f || f->state != RUN) stop("
MACRO = "if (!emu::B.cur || emu::B.cur->state != emu::RUN) emu::stop("
MASK = 'if (mask != 0xFFFFFFFFu) emu::stop("a ballot over part of a warp"); '
SHUFFLE = 'static_assert(sizeof(T) == 4, "32-bit shuffles"); if (mask != 0xFFFFFFFFu) stop("a shuffle over part of a warp"); '
IN = "uint32_t in[2]; memcpy(in, &v, 4); in[1] = %s; T r; memcpy(&r, warp_op("
# The file, the head of the function, and how its body begins: nothing in front of the check is of a lane.
VOTES = (
    ("emu/cuda_emu.h", "inline Lane& warp_op(", NO_LANE),
    ("emu/cuda_emu.h", "inline T shuffle(", SHUFFLE + IN % "KIND == 1 ? o & 31u : o"),
    ("emu/cuda_emu.h", "inline T shuffle_index(",
     SHUFFLE + 'if (width != 32u) stop("a shuffle of another width than the warp"); if (from > 31u) stop("a shuffle reads past the warp"); ' + IN % "from"),
    ("emu/cuda_emu.h", "inline T shuffle_down(",
     "constexpr bool listed = " + " || ".join(f"std::is_same_v<T, {t}>" for t in
     ("int", "uint32_t", "float", "long", "unsigned long", "long long", "unsigned long long", "double")) + "; "
     'static_assert(listed || (std::is_class_v<T> && (std::is_trivially_copyable_v<T> || pair_class<T>) && (sizeof(T) == 2 || sizeof(T) == 4)), "__shfl_down_sync does not take this type"); '
     'if (mask != 0xFFFFFFFFu) stop("a down shuffle over part of a warp"); if (width != 32) stop("a down shuffle of another width than the warp"); '
     'if (o > 31u) stop("a down shuffle by more than 31 lanes"); uint32_t words[2] = {}, in[2]; memcpy(words, &v, sizeof v); '
     "for (uint32_t k = 0; 4u * k < sizeof(T); ++k) { in[0] = words[k]; in[1] = o; memcpy(&words[k], warp_op("),
    ("emu/cuda_builtins.h", "uint32_t __ballot_sync(uint32_t mask, bool p)", MASK + "const uint32_t in = p; return emu::warp_op("),
    ("emu/cuda_builtins.h", "uint32_t __ballot_sync(uint32_t mask, int p)", MASK + "const uint32_t in = p != 0; return emu::warp_op("),
    ("emu/cuda_builtins.h", "inline int warp_vote(", NO_LANE),
    ("emu/cuda_builtins.h", "inline uint32_t reduce(", NO_LANE),
    ("emu/cuda_builtins.h", "inline uint32_t match(", NO_LANE),
    ("emu/cuda_emu.h", "inline void ldmatrix_x2(", "running_lane(); "),
    ("emu/cuda_emu.cpp", "uint32_t active_mask(", NO_LANE),
    ("emu/cuda_builtins.h", "#define __syncthreads_or(", "static thread_local uint32_t arrived = 0; static thread_local int pending = 0, result = 0; " + MACRO),
    ("emu/cuda_builtins.h", "#define CUDA_EMU_BLOCK_VOTE(", "static thread_local uint32_t arrived = 0; static thread_local int pending = 0, result = 0; " + MACRO),
    ("emu/cuda_emu.h", "inline void running_lane()", NO_LANE),
    ("emu/cuda_emu.h", "void mma_k16(", "running_lane(); "),
    ("emu/mma_gb10.h", "void e4m3(", 'static_assert(BYTE_A < 4 && THREAD_A < 2 && BYTE_B < 4 && THREAD_B < 4, "selectors of scale_vec::1X"); running_lane(); '),
    ("emu/mxf4_emu.h", "void mma_mxf4_grouped(",
     'static_assert((BYTE_A == 0 || BYTE_A == 2) && THREAD_A < 2 && (BYTE_B == 0 || BYTE_B == 2) && THREAD_B < 4, "selectors of scale_vec::2X"); running_lane(); '),
    ("emu/mxf4_emu.h", "void mma_mxf4_fragments(",
     'static_assert((BYTE_A == 0 || BYTE_A == 2) && THREAD_A < 2 && (BYTE_B == 0 || BYTE_B == 2) && THREAD_B < 4, "selectors of scale_vec::2X"); if (!emu::B.cur || emu::B.cur->state != emu::RUN) emu::stop("MXFP4 outside a running lane"); '),
    ("emu/mma_exact.h", "inline void issue(", "running_lane(); "),
    ("emu/mma_exact.h", "inline void fp16(", NO_LANE),
    ("emu/mma_int.h", "inline void issue(", 'static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two\'s complement int"); ' + NO_LANE),
    ("emu/cuda_emu.cpp", "void block_sync(", NO_BLOCK),
    ("emu/cuda_emu.cpp", "void block_barrier(", NO_BLOCK),
    ("emu/cuda_emu.cpp", "void warp_barrier(", NO_BLOCK),
)


def body(text, head):
    if text.count(head) != 1:
        raise SystemExit(f"{head} is there {text.count(head)} times")
    behind = re.sub(r"//[^\n]*|/\*.*?\*/|\\\n", " ", text[text.index(head):], flags=re.S)
    return " ".join(behind[behind.index("{") + 1:].split())


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    wrong = 0
    for name, head, want in VOTES:
        begins = body((root / name).read_text(), head)
        if not begins.startswith(want):
            wrong += 1
            print(f"{name}, {head}: begins with\n  {begins[:len(want)]}\n and not with\n  {want}")
    print(f"{len(VOTES)} functions, {wrong} without the check at the start")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())

"""One child per scenario. Accept exact bytes or a checked diagnostic followed by SIGABRT."""
import os
import resource
import signal
import struct
import subprocess
import sys

ENV = dict(os.environ, CUDA_EMU_BLOCK_ORDER="ascending", CUDA_EMU_WARP_ORDER="ascending")
MODE = "MXFP4 requires p1::emu_rounding 0 or 1"


def run(name):
    return subprocess.run([sys.argv[1], name], env=ENV, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=5)


def values(name, words):
    p = run(name)
    if p.returncode or p.stderr or len(p.stdout) != len(words) * 4:
        raise ValueError((name, p.returncode, p.stderr, len(p.stdout)))
    for i, (actual,) in enumerate(struct.iter_unpack("<I", p.stdout)):
        if actual != words[i]:
            frame, offset = divmod(i, 128)
            lane, slot = divmod(offset, 4)
            raise ValueError((name, frame, lane, slot, hex(actual), hex(words[i])))


def refuse(name, text, lane=31, block="0.0.0"):
    p = run(name)
    expected = (f"cuda_emu: {text} (block {block}, thread {lane}, warp 0, lane {lane})\n"
                "mxf4 test: intact\n").encode()
    if p.returncode != -signal.SIGABRT or p.stdout or p.stderr != expected:
        raise ValueError((name, p.returncode, len(p.stdout), p.stderr))


def zeros():
    for _ in range(2):
        for mask in range(4):
            for lane in range(32):
                for slot in range(4):
                    i = lane // 4 + 8 * (slot // 2)
                    j = 2 * (lane % 4) + slot % 2
                    tag = 1 + 16 * (i % 8) + 4 * (j // 2) + 2 * (i // 8) + j % 2
                    poisoned = ((mask & 1) and i == 10) or ((mask & 2) and j == 5)
                    yield 0x7fffffff if poisoned else 0x3f800000 + (tag << 15)


def modes():
    values("ties", ([0x3f800001] * 128 + [0x3f800000] * 128 + [0x3f800001] * 128) * 4)
    values("zero", list(zeros()))
    for name in ("256", "257", "65536", "65537", "-256", "poison"):
        refuse(name, MODE)
    refuse("disagree", "the lanes of an MXFP4 mma disagree on the rounding")
    refuse("missing", "a warp instruction this lane does not take part in", 7)
    refuse("mixed", "the lanes of a warp are at different instructions", 7)
    print("MXFP4: 20 frames, 2560 raw words, 9 checked refusals")


def context():
    for variant in ("valid", "mode", "unread"):
        reason = "MXFP4 outside a running lane"
        refuse("before-" + variant, reason, 0)
        refuse("after-" + variant, reason, 0, "1.1.1")
        refuse("callback-" + variant, reason)
    for site, lane, block in (("before", 0, "0.0.0"), ("after", 0, "1.1.1"), ("callback", 31, "0.0.0")):
        refuse(site + "-grid", "a warp instruction outside a running lane", lane, block)
    for name in ("grid-selectors", "grid-legacy"):
        refuse(name, "the lanes of a warp are at different instructions", 7)
    print("MXFP4: 12 context refusals, 4 complete precursor warps, 2 grid conflicts")


if __name__ == "__main__":
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    {"modes": modes, "context": context}[sys.argv[2]]()

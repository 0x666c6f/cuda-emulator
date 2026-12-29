# SPDX-License-Identifier: Apache-2.0
"""Replay the assembled PTX programs against GB10 digests and analytical counters."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import decode  # noqa: E402
import gb10  # noqa: E402
import project  # noqa: E402

GOLD = {
    "transfer": (
        313344,
        "57c386e91784d37723674dee0fc7c315f47ad06b42641d148465f2d4d1a64f9b",
    ),
    "sweep": (
        34603520,
        "40e7d7c0471a330df16965ddefd675ea56314b962b110d18554302e8fa7a4a72",
    ),
}


def collect(exe, name, directory):
    base = directory / name
    got = bytearray(subprocess.check_output([exe, str(base)]))
    size, digest = GOLD[name]
    assert len(got) == size and hashlib.sha256(got).hexdigest() == digest, name
    # Change an actual output, not the guard or input echo.
    at = 4 * ((512 if name == "sweep" else 19) * 128 * 4 + 64 + 32)
    got[at] ^= 1
    assert hashlib.sha256(got).hexdigest() != digest
    expected = [737280] if name == "sweep" else [4712, 13832, 22952, 32072]
    mapping = json.loads((HERE / (name + ".map.json")).read_text())
    assert (
        mapping["ptx_sha256"]
        == hashlib.sha256((HERE / (name + ".ptx")).read_bytes()).hexdigest()
    )
    for j in range(1 if name == "sweep" else 4):
        profile = gb10.loads((directory / f"{name}-{j}.json").read_text())[0]
        estimate = gb10.predict(profile)
        assert estimate["occupancy"]["blocks_per_sm"] == 12
        assert estimate["predicted_us"] > 0
        assert profile["kernel"] == name
        sites = (directory / f"{name}-{j}.sites").read_text()
        enriched = project.project(profile, mapping, sites)
        assert sum(enriched["native_issue"].values()) == expected[j]
        assert (
            gb10.predict(enriched)["compiler_attribution"]
            and not estimate["compiler_attribution"]
        )
        rows = sites.splitlines()
        for bad in (["bad"] + rows[1:], rows[:-1], [rows[0], "0 0 0"] + rows[2:]):
            try:
                project.project(profile, mapping, "\n".join(bad))
            except ValueError:
                pass
            else:
                raise AssertionError("incorrectly accepted site data")
        yield profile["counts"]


def check_stream(exe, directory):
    warps = 19 * 4
    for j, c in enumerate(collect(exe, "transfer", directory)):
        turns = 1 + 5 * j
        assert (
            c["read"]
            == c["written"]
            == c["shared_read"]
            == c["shared_write"]
            == 512 * warps
        )
        assert (
            c["warps"]["async"] == c["warps"]["shuffle"] == c["warps"]["fma"] == warps
        )
        assert c["divergent"] == warps and c["splits"] == 3 * warps
        assert c["warps"]["branch"] == (1 + turns) * warps
        assert c["warps"]["multiply"] == (1 + turns) * warps
        assert c["warp_max"] == 39 + 4 * turns
        # The four scalar writes each touch 16 sectors per warp. One
        # 16-byte copy per lane reads the same 16 sectors only once.
        assert c["read_sectors"] == 16 * warps and c["write_sectors"] == 64 * warps
        assert c["excess_sectors"] == 48 * warps and c["uncoalesced"] == 4 * warps
        assert c["waves"] == 8 * warps and c["bank_peak"] == 1 and not c["bank_extra"]


def check_sweep(exe, directory):
    lanes = 65536
    warps = lanes // 32
    (c,) = collect(exe, "sweep", directory)
    code = decode.select((HERE / "sweep.ptx").read_text(), "sweep")
    mix = Counter(gb10_name(k) for k, *_ in code.ops)
    assert c["warp_max"] == len(code.ops) == 298
    assert not c["splits"] and not c["divergent"]
    for k, n in mix.items():
        assert c["warps"][k] == n * warps
        assert c["lanes"][k] == n * lanes
    assert c["local_read"] == c["local_write"] == 16 * lanes
    assert c["shared_read"] == c["shared_write"] == 40 * lanes
    assert c["read"] == 67 * lanes and c["written"] == 117 * 4 * lanes
    assert c["write_sectors"] == 117 * lanes and c["read_sectors"] == 11 * 16 * warps
    assert (
        c["waves"] == 18 * warps
        and c["bank_extra"] == 22 * warps
        and c["bank_peak"] == 4
    )
    return {action for _, action, *_ in code.ops}


def gb10_name(k):
    return "".join(
        ("_" if i and ch.isupper() else "") + ch.lower() for i, ch in enumerate(k)
    )


def refusals(exe, directory):
    src = (HERE / "transfer.ptx").read_text()
    transfer = decode.select(src, "transfer")
    # A small hand-authored disassembly exercises preamble, predication,
    # source-line reuse and unreachable padding independently of nvdisasm.
    fragment = f""".text.transfer:
    //## File ".nv_debug_ptx_txt", line 14
    /*0000*/ LDC R1, c[0x0][0x37c] ;
    //## File ".nv_debug_ptx_txt", line {transfer.source_lines[3]}
    /*0010*/ @!P2 IMAD.WIDE R0, R2, R4, RZ ;
    /*0020*/ EXIT ;
    /*0030*/ BRA loop ;
    /*0040*/ NOP ;
    """
    assert project.prepare(src, "transfer", fragment)["native"] == [
        [-1, "move"],
        [3, "wide"],
        [3, "control"],
    ]
    for bad in (
        fragment.replace("LDC ", "UNKNOWN "),
        fragment.replace("line 14", "line 5000"),
        fragment.replace("IMAD.WIDE", "CALL.REL"),
    ):
        try:
            project.prepare(src, "transfer", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted unsupported native mapping")
    for needle, replacement, error in (
        ("sm_121a", "sm_120", "target"),
        ("add.s32", "add.sat.s32", "add.sat.s32"),
        ("bar.sync 0", "bar.sync 1", "bar.sync 1"),
        ("cp.async.wait_group 0", "cp.async.wait_group 4", "wait_group 4"),
        ("ld.shared.v4.u32", "ld.shared.v8.u32", "v8.u32"),
        ("fma.rn.f32", "fma.rz.f32", "fma.rz.f32"),
        ("vote.sync.ballot.b32", "vote.ballot.b32", "vote.ballot.b32"),
        ("%tid.x", "%tid.z", "%tid.z"),
        ("bra LEFT", "bra NOWHERE", "NOWHERE"),
        ("@%p2 bra LEFT;", "@%p2 exit;", "exit"),
        ("@%p2 bra LEFT;", "@%r18 bra LEFT;", "%r18"),
        ("%r12, %r13, %r14,", "%r12, %r12, %r14,", "duplicate destination"),
        ("input_ptr,", "input_ptr,,", "empty parameter"),
        ("%r20, 33,", "%r20, 033,", "033"),
        ("%r20, 33,", "%r20, 18446744073709551616,", "18446744073709551616"),
        (".maxntid 128", ".maxntid 128,2,1", "launch bounds"),
        (".align 16", ".align 3", "alignment"),
        ("ret;", "ret;\n    unknown.b32 %r2, %r1;", "unknown.b32"),
    ):
        assert needle in src
        try:
            decode.select(src.replace(needle, replacement, 1), "transfer")
        except ValueError as exc:
            assert error in str(exc), (error, str(exc))
        else:
            raise AssertionError(replacement)
    src = (
        (HERE / "sweep.ptx")
        .read_text()
        .replace("mov.u64 %rd13, local_words;", "mov.u64 %rd13, %rd8;")
    )
    try:
        decode.select(src, "sweep")
    except ValueError as exc:
        assert "escaped L2 policy" in str(exc)
    else:
        raise AssertionError("policy escape")
    for fault, text in (
        ("range", "unregistered global address"),
        ("undef", "undefined PTX register"),
        ("write", "attempted write to input"),
        ("size", "parameter mismatch"),
        ("lanes", "geometry"),
        ("align", "unaligned PTX access"),
    ):
        proc = subprocess.run(
            [exe, str(directory / "negative"), fault],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.returncode and text in proc.stderr, (fault, proc.stderr)
    return {action for _, action, *_ in transfer.ops}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as location:
        d = Path(location)
        check_stream(sys.argv[1], d)
        actions = check_sweep(sys.argv[2], d) | refusals(sys.argv[1], d)
        assert len(actions) == 95
        print(
            "GB10 replay, full-domain short inputs, 95 trace actions and negative controls passed"
        )

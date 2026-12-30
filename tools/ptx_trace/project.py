#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Optional issue projection from PTX site visits and nvdisasm -gp.

The line table ties a machine instruction to a PTX source line. A machine
instruction may be hoisted, fused or predicated. The projection estimates
issued warps. It is not a hardware counter or an exact execution trace.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode  # noqa: E402
import gb10  # noqa: E402

GROUPS = {
    "logic": "LOP3 SHF FLO PLOP3 PRMT VIMNMX",
    "predicate": "ISETP SEL FSEL P2R",
    "integer": "IADD IADD3 LEA IMNMX",
    "multiply": "IMAD",
    "float": "FMUL FMNMX FADD",
    "fma": "FFMA",
    "paired": "HFMA2 HADD2",
    "special": "MUFU F2I POPC",
    "convert": "F2FP I2F",
    "uniform": "ULEA UIADD3 UISETP UMOV UIMAD USHF ULOP3 UVIMNMX UI2F UF2I USEL UFLO S2UR R2UR",
    "move": "LDC LDCU S2R CS2R MOV",
    "vote": "VOTE VOTEU REDUX",
    "shuffle": "SHFL",
    "branch": "BRA",
    "control": "BSSY BSYNC EXIT CALL RET PREEXIT BREAK",
    "sync": "BAR ACQBULK ENDCOLLECTIVE WARPSYNC LDGDEPBAR DEPBAR",
    "memory": "LDS STS LDG LD STG ATOMS LDGSTS STL LDL",
}
TYPES = {word: group for group, words in GROUPS.items() for word in words.split()}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def group(op, helper=False):
    base = op.split(".", 1)[0]
    if op == "IMAD.WIDE" or op.startswith("IMAD.WIDE."):
        return "wide"
    if base == "FLO" and not helper:
        return "special"
    require(base in TYPES, "unknown native instruction " + op)
    return TYPES[base]


def read_unit(text, symbol):
    token = ".text." + symbol + ":"
    require(
        text.splitlines().count(token) == 1,
        "missing or ambiguous native entry " + symbol,
    )
    source = None
    asm, helper = [], []
    current = asm
    for line in ("\n" + text + "\n").split("\n" + token + "\n", 1)[1].splitlines():
        if line.startswith(("\t.section", ".text.")):
            break
        if line.startswith("$__internal_"):
            require(
                current is asm and "sm20_div_u64" in line,
                "unknown native helper " + line,
            )
            current = helper
        m = re.match(r'\s*//## File ".nv_debug_ptx_txt", line (\d+)', line)
        if m:
            source = int(m[1])
        if re.match(r"\s*/\*[a-fA-F0-9]+\*/", line):
            m = re.match(
                r"\s*/\*[a-fA-F0-9]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z_0-9.]+)\b", line
            )
            require(
                m and source, "missing PTX source or unexpected disassembly " + line
            )
            if not m[1].startswith("NOP"):
                current.append((source, m[1]))
    while asm and asm[-1][1] == "BRA":
        asm.pop()
    require(bool(asm), "empty native entry")
    if helper:
        while helper and not helper[-1][1].startswith("RET"):
            helper.pop()
        require(
            helper and sum(y.startswith("RET") for _, y in helper) == 1,
            "unexpected native helper return",
        )
    return asm, helper


def prepare(source, entry, annotated):
    program = decode.select(source, entry)
    by_line = {line: i for i, line in enumerate(program.source_lines)}
    asm, helper = read_unit(annotated, entry)
    native = []
    for line, op in asm:
        index = by_line.get(line, -1)
        require(
            index >= 0 or line < program.source_lines[0], f"unmapped PTX line {line}"
        )
        if op.startswith("CALL"):
            require(helper, "unattributed native call")
            native.extend([index, group(m, True)] for _, m in helper)
        native.append([index, group(op)])
    require(sum(pc == -1 for pc, _ in native) <= 16, "unrecognized native prologue")
    return {
        "entry": entry,
        "ptx_sha256": program.digest,
        "annotated_sha256": hashlib.sha256(annotated.encode()).hexdigest(),
        "classes": [
            re.sub(r"([A-Z])", r"_\1", k).lstrip("_").lower() for k, *_ in program.ops
        ],
        "native": native,
    }


def project(p, code, visits):
    lines = visits.splitlines()
    classes = code["classes"]
    require(lines and lines[0] == code["ptx_sha256"], "wrong PTX input")
    require(len(lines) == len(classes) + 1, "wrong site count")
    visits = [list(map(int, line.split())) for line in lines[1:]]
    warp, lane = Counter(), Counter()
    forks = 0
    for k, (w, n, b) in zip(classes, visits):
        require(k in gb10.KINDS and 0 <= b <= w <= n <= 32 * w, "bad site counts")
        require(not b or k == "branch", "non-branch split")
        warp[k] += w
        lane[k] += n
        forks += b
    c = p["counts"]
    for actual, field in ((warp, "warps"), (lane, "lanes")):
        require(
            all(actual[k] == v for k, v in c[field].items()),
            "visits disagree with " + field,
        )
    require(forks == c["divergent"], "branch counts disagree")
    require("native_issue" not in p, "repeated compiler attribution")
    issue = dict.fromkeys(gb10.ISSUE, 0)
    full = p["blocks"] * gb10.div_up(p["threads"], 32)
    for index, key in code["native"]:
        require(
            type(index) is int and -1 <= index < len(visits) and key in issue,
            "bad native site",
        )
        issue[key] += full if index == -1 else visits[index][0]
    out = dict(p, native_issue=issue)
    gb10.predict(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    export = sub.add_parser("prepare", help="join PTX and matching nvdisasm -gp output")
    export.add_argument("ptx", type=Path)
    export.add_argument("entry")
    export.add_argument("disassembly", type=Path)
    use = sub.add_parser(
        "project", help="attribute native issue counts to one complete grid"
    )
    use.add_argument("grid", type=Path)
    use.add_argument("sites", type=Path)
    use.add_argument("mapping", type=Path)
    args = parser.parse_args()
    try:
        if args.operation == "prepare":
            data = prepare(
                args.ptx.read_text(), args.entry, args.disassembly.read_text()
            )
        else:
            (p,) = gb10.loads(args.grid.read_text())
            data = project(
                p, json.loads(args.mapping.read_text()), args.sites.read_text()
            )
        print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

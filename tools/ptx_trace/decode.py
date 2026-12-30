#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lower a trusted, assembled, one-dimensional sm_121a PTX entry for counter collection.

This is an experimental reader. No targets, names, registers or operand
expressions in the input are copied verbatim into generated C++.
"""

import argparse
import hashlib
import io
from pathlib import Path
import re

# opcode, class, action. The trace reader refuses every other arithmetic form.
TABLE = """
add.rn.f32             Float       AddF
add.s32                Integer     Add
add.s64                Wide        Add64
add.u64                Wide        Add64
and.b16                Logic       And16
and.b32                Logic       And32
and.b64                Wide        And64
and.pred               Predicate   And32
clz.b32                Special     Clz
cvt.f32.f16            Convert     Half
cvt.rn.f16x2.e2m1x2    Convert     Fp4
cvt.rn.f16x2.e4m3x2    Convert     Fp8
cvt.u16.u32            Move        Narrow16
cvt.u16.u8             Move        Narrow8
cvt.u32.u16            Move        Narrow16
cvt.u32.u64            Move        Mov32
cvt.u64.u32            Move        Mov32
cvt.u8.u32             Move        Narrow8
cvta.to.global.u64     Move        Mov64
div.u32                Divide      Div
div.u64                Divide      Div64
fma.rn.f32             Fma         FmaF
mad.lo.s32             Multiply    Mad
mad.lo.s64             Wide        Mad64
max.f32                Float       MaxF
max.u32                Integer     Max
max.u64                Wide        Max64
min.u32                Integer     Min
min.u64                Wide        Min64
mov.b32                Move        Mov32
mov.b64                Move        Mov64
mov.f32                Move        Mov32
mov.hi.b32             Move        High16
mov.pred               Move        Mov32
mov.u32                Move        Mov32
mov.u64                Move        Mov64
mul.lo.s32             Multiply    Mul
mul.lo.s64             Wide        Mul64
mul.rn.f32             Float       MulF
mul.wide.u32           Wide        MulWide
neg.s32                Integer     Neg
not.b32                Logic       Not
not.pred               Predicate   NotP
or.b32                 Logic       Or32
or.b64                 Wide        Or64
or.pred                Predicate   Or32
popc.b32               Special     Pop
redux.sync.min.u32     Vote        ReduceMin
rem.u32                Divide      Rem
selp.b32               Predicate   Select
selp.b64               Predicate   Select64
selp.f32               Predicate   Select
selp.u32               Predicate   Select
setp.eq.s16            Predicate   EqS16
setp.eq.s32            Predicate   EqS32
setp.eq.s64            Predicate   EqS64
setp.ge.u32            Predicate   GeU32
setp.ge.u64            Predicate   GeU64
setp.gt.s32            Predicate   GtS32
setp.gt.u32            Predicate   GtU32
setp.gt.u64            Predicate   GtU64
setp.le.u32            Predicate   LeU32
setp.le.u64            Predicate   LeU64
setp.lt.s32            Predicate   LtS32
setp.lt.u32            Predicate   LtU32
setp.lt.u64            Predicate   LtU64
setp.ne.s16            Predicate   NeS16
setp.ne.s32            Predicate   NeS32
setp.ne.s64            Predicate   NeS64
shf.l.wrap.b32         Logic       Left
shf.r.wrap.b32         Logic       Right
shfl.sync.bfly.b32     Shuffle     Bfly
shfl.sync.idx.b32      Shuffle     Idx
shfl.sync.up.b32       Shuffle     Up
shl.b32                Logic       Shl
shl.b64                Wide        Shl64
shr.u32                Logic       Shr
shr.u64                Wide        Shr64
sub.s32                Integer     Sub
sub.s64                Wide        Sub64
vote.sync.any.pred     Vote        Any
vote.sync.ballot.b32   Vote        Ballot
xor.b32                Logic       Xor32
"""
OPS = {a: (b, c) for a, b, c in (line.split() for line in TABLE.strip().splitlines())}
MEMORY = """
ld.global.f32
ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32
ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32
ld.global.nc.f32
ld.global.nc.u32
ld.global.nc.u8
ld.global.u16
ld.global.u32
ld.local.v4.u32
ld.param.u32
ld.param.u64
ld.param.v2.u32
ld.shared.f32
ld.shared.u32
ld.shared.v2.u32
ld.shared.v4.f32
ld.shared.v4.u32
ld.u32
ld.u64
st.global.f32
st.global.u32
st.local.v4.u32
st.shared.f32
st.shared.u32
st.shared.v2.u32
""".split()

ONE = set(
    "Mov32 Mov64 High16 Narrow8 Narrow16 Not Neg Clz Pop Fp4 Fp8 Half NotP".split()
)
THREE = set("Right Left Mad Mad64 FmaF Select Select64".split())
SPECIAL = {"%tid.x": 1, "%ntid.x": 2, "%ctaid.x": 3, "%nctaid.x": 4}
# The compiler uses a block-local, single-use 16-bit throwaway and a single
# short-lived byte register. Recognize these two scopes, reject other nested
# declarations and shadowing. A discard does not add a dynamic instruction.
DISCARD = r"\{\s*\.reg\s+\.b16\s+tmp;\s*mov\.b32\s*\{tmp,\s*(%rs\d+)\},\s*(%\w+);\s*\}"
BYTE_SCOPE = (
    r"\{\s*\.reg\s+\.b8\s+t;\s*cvt\.u8\.u32\s+t,\s*(%\w+);\s*"
    r"(cvt\.rn\.f16x2\.e[24]m[13]x2)\s+(%\w+),\s*t;\s*\}"
)


def need(ok, what):
    if not ok:
        raise ValueError(f"unsupported or invalid PTX: {what}")


def vector(text):
    if text.startswith("{") and text.endswith("}"):
        return [s.strip() for s in text[1:-1].split(",")]
    return [text]


def align(value, size):
    need(size in (1, 2, 4, 8, 16, 32, 64, 128), f"alignment {size}")
    return (value + size - 1) // size * size


def select(text, symbol):
    digest = hashlib.sha256(text.encode()).hexdigest()
    text = re.sub(r"//[^\n]*", "", text)
    for directive, pattern in (
        ("version", r"9\.[0-9]+"),
        ("target", "sm_121a"),
        ("address_size", "64"),
    ):
        options = re.findall(r"^\s*\." + directive + r"\s+([^\n]+)$", text, re.M)
        need(
            len(options) == 1 and re.fullmatch(pattern, options[0].strip()),
            directive + " " + str(options),
        )
    ext = re.findall(
        r"^\s*\.extern\s+\.shared\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[\];", text, re.M
    )
    need(re.fullmatch(r"[a-zA-Z_]\w*", symbol), symbol)
    # Select one entry without consuming other functions or inline scopes.
    # Inline scopes can themselves terminate at the left margin.
    starts = list(
        re.finditer(
            r"^(?:\.visible\s+)?\.entry\s+"
            + re.escape(symbol)
            + r"\s*\(([^()]*)\)\s*(?:\.maxntid\s+(\d+)\s*)?"
            r"(?:\.minnctapersm\s+\d+\s*)?\{",
            text,
            re.M,
        )
    )
    need(len(starts) == 1, "entry or launch bounds " + symbol)
    start = starts[0]
    depth = 1
    for end in re.finditer("[{}]", text[start.end() :]):
        depth += 1 if end[0] == "{" else -1
        if not depth:
            result = Entry(
                start[1],
                int(start[2] or 1024),
                text[start.end() : start.end() + end.start()],
                ext,
                text.count("\n", 0, start.end()) + 1,
            )
            result.digest = digest
            return result
    raise ValueError(f"unclosed PTX entry {symbol}")


class Entry:
    def __init__(self, args, maxntid, body, ext, first_line):
        need(0 < maxntid <= 1024, "maxntid")
        self.maxntid = maxntid
        self.reg = dict(SPECIAL)
        self.predicates = set()
        self.const = {0: 0}
        self.next = 5
        self.scalar = {}
        self.params = []
        offset = 0
        for line in args.split(",") if args.strip() else ():
            line = line.strip()
            need(line, "empty parameter")
            u = re.fullmatch(
                r"\.param\s+\.u(32|64)(?:\s+\.ptr\s+\.align\s+1)?\s+(\w+)", line
            )
            b = re.fullmatch(r"\.param\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[(\d+)\]", line)
            need(u or b, line)
            if u:
                a = n = int(u[1]) // 8
                name = u[2]
            else:
                a, n, name = int(b[1]), int(b[3]), b[2]
            offset = align(offset, a)
            need(name not in self.scalar and n > 0 and offset + n <= 32764, line)
            self.params.append((offset, n))
            self.scalar[name] = offset
            offset += n
        self.arg_size = offset
        self.shared = self.local = 0
        self.labels = {}
        self.code = []
        need(
            "mov.hi.b32" not in body and "%__ptx_octet" not in body,
            "reserved trace operand",
        )

        # Preserve source lines for the optional compiler issue projection.
        def compact(match):
            need("\n" not in match[0], "multi-line discarded register")
            return match.expand(r"mov.hi.b32 \1, \2;")

        def octet(match):
            need(match[0].count("\n") == 4, "byte register scope")
            return match.expand(
                r"\n\ncvt.u8.u32 %__ptx_octet, \1;\n\2 \3, %__ptx_octet;\n"
            )

        body = re.sub(DISCARD, compact, body)
        if re.search(BYTE_SCOPE, body):
            body = ".reg .b8 %__ptx_octet;\n" + re.sub(BYTE_SCOPE, octet, body)
            first_line -= 1
        self.source_lines = []
        for lineno, group in enumerate(body.splitlines(), first_line):
            group = group.strip()
            if not group:
                continue
            inline = re.fullmatch(r"\{\s*([^{}]+;)\s*\}", group)
            if inline:
                need(not inline[1].lstrip().startswith("."), group)
                group = inline[1].strip()
            if re.fullmatch(r"[\w$]+:", group):
                need(group[:-1] not in self.labels, group)
                self.labels[group[:-1]] = len(self.code)
                continue
            need(group.count(";") == 1 and group.endswith(";"), group)
            s = group[:-1].strip()
            if s.startswith(".reg"):
                d = re.fullmatch(
                    r"\.reg\s+\.(pred|b(?:8|16|32|64))\s+(%\w+)(?:<(\d+)>)?", s
                )
                need(d, s)
                count = int(d[3] or 1)
                need(count > 0 and self.next + count < 65536, s)
                for i in range(count):
                    ident = d[2] + str(i) if d[3] else d[2]
                    need(ident not in self.reg, ident)
                    self.reg[ident] = self.next
                    if d[1] == "pred":
                        self.predicates.add(ident)
                    self.next += 1
                continue
            if s == '.pragma "nounroll"':
                continue
            s = re.sub(
                r"^\.shared\s+\.align\s+4\s+\.u32\s+(\w+)$",
                r".shared .align 4 .b8 \1[4]",
                s,
            )
            area = re.fullmatch(
                r"\.(local|shared)\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[(\d+)\]", s
            )
            if area:
                cursor = align(getattr(self, area[1]), int(area[2]))
                size = int(area[4])
                need(
                    area[3] not in self.scalar
                    and size > 0
                    and cursor + size <= 128 * 1024,
                    s,
                )
                self.scalar[area[3]] = cursor
                setattr(self, area[1], cursor + size)
                continue
            self.code.append(s)
            self.source_lines.append(lineno)
        self.dynamic = False
        for a, e in ext:
            if not re.search(r"\b" + re.escape(e) + r"\b", body):
                continue
            need(
                e not in self.scalar and self.shared == 0,
                "combined static and extern shared",
            )
            self.scalar[e] = 0
            self.dynamic = True
        self.start = self.next
        self.ops = []
        self.policies = set()
        for i, s in enumerate(self.code):
            try:
                self.ops.append(self.lower(s))
            except (ValueError, KeyError, IndexError) as err:
                raise ValueError(f"PTX instruction {i} ({s}): {err}") from err
        need(self.next < 65536 and 0 < len(self.ops) < 1_000_000, "program capacity")
        for s in self.code:
            if not s.startswith("createpolicy.") and "cache_hint" not in s:
                need(
                    not self.policies.intersection(re.findall(r"%\w+", s)),
                    "escaped L2 policy: " + s,
                )

    def index(self, s):
        if s in self.reg:
            return self.reg[s]
        if s in self.scalar:
            c = self.scalar[s]
        elif re.fullmatch(r"0[fF][a-fA-F0-9]{8}", s):
            c = int(s[2:], 16)
        elif re.fullmatch(r"-?(?:0|[1-9][0-9]*)", s):
            c = int(s)
            need(-(1 << 63) <= c < (1 << 64), s)
            c %= 1 << 64
        else:
            raise ValueError("operand " + s)
        need(0 <= c < 1 << 64, s)
        if c not in self.const:
            self.const[c] = self.next
            self.next += 1
        return self.const[c]

    def lower(self, s):
        words = s.split(None, 1)
        op = words[0]
        if op[0] == "@":
            pred = op[1:]
            target = words[1].split()
            need(len(target) == 2 and target[0] == "bra" and pred in self.predicates, s)
            return ("Branch", "If", [], [self.index(pred)], 0, self.labels[target[1]])
        operands = (
            []
            if len(words) == 1
            else [v.strip() for v in re.split(r",\s*(?![^{}]*\})", words[1])]
        )

        def make(kind, name, d=(), a=(), width=0, offset=0):
            need(len(d) <= 4 and all(k in self.reg and k not in SPECIAL for k in d), d)
            need(len(set(d)) == len(d), "duplicate destination")
            need(len(a) <= 5 and -(1 << 31) <= offset < 1 << 31, a)
            return (
                kind,
                name,
                [self.index(x) for x in d],
                [self.index(x) for x in a],
                width,
                offset,
            )

        def addr(expr):
            m = re.fullmatch(r"\[([%\w]+)(?:\+(-?\d+))?\]", expr)
            need(m, expr)
            return m[1], int(m[2] or 0)

        if op == "mov.b64" and len(operands) == 2 and "{" in s:
            d, a = map(vector, operands)
            need(sorted([len(d), len(a)]) == [1, 2], s)
            return make("Move", "Unpack" if len(d) == 2 else "Pack", d, a)
        if op in OPS:
            kind, action = OPS[op]
            dest = operands[0].split("|")
            n = (
                4
                if kind == "Shuffle"
                else 1
                if action in ONE
                else 3
                if action in THREE
                else 2
            )
            need(
                len(operands) == n + 1 and len(dest) == (2 if kind == "Shuffle" else 1),
                s,
            )
            return make(kind, action, dest, operands[1:])
        if op in ("bra.uni", "bra") and len(operands) == 1:
            return make("Control", "Jump", offset=self.labels[operands[0]])
        if op == "ret" and not operands:
            return make("Control", "Return")
        if (
            op == "cp.async.cg.shared.global"
            and len(operands) == 3
            and operands[2] == "16"
        ):
            d, x = addr(operands[0])
            a, y = addr(operands[1])
            need(x == y == 0, s)
            return make("Async", "AsyncCopy", a=[a, d], width=16)
        if op == "cp.async.commit_group" and not operands:
            return make("Commit", "AsyncCommit")
        if op == "cp.async.wait_group" and operands in (["1"], ["0"]):
            return make("Wait", "Wait" + operands[0])
        if op == "bar.sync" and operands == ["0"]:
            return make("BlockBarrier", "BlockSync")
        if op == "bar.warp.sync" and operands == ["-1"]:
            return make("WarpBarrier", "WarpSync")
        if (
            op in ("griddepcontrol.launch_dependents", "griddepcontrol.wait")
            and not operands
        ):
            return make("Fence", "GridDependency")
        if (
            op == "createpolicy.fractional.L2::evict_first.b64"
            and len(operands) == 2
            and operands[1] == "1.0"
        ):
            self.policies.add(operands[0])
            return make("Move", "Policy", d=[operands[0]])
        if op in ("atom.shared.add.u32", "atom.shared.min.u32") and len(operands) == 3:
            a, x = addr(operands[1])
            return make(
                "SharedAtomic",
                "SAdd" if "add" in op else "SMin",
                operands[:1],
                [a, operands[2]],
                4,
                x,
            )
        m = re.fullmatch(
            r"(ld|st)(?:\.(param|global|shared|local))?(?:\.nc)?"
            r"(\.L1::no_allocate\.L2::cache_hint\.L2::256B)?(?:\.v([24]))?\.[ubf](8|16|32|64)",
            op,
        )
        if m and op in MEMORY:
            load = m[1] == "ld"
            space = m[2] or "global"
            need(len(operands) == (3 if m[3] else 2) and (load or space != "param"), s)
            if m[3]:
                need(
                    operands[2] in self.policies
                    and operands[2]
                    not in re.findall(r"%\w+", operands[0] + operands[1]),
                    s,
                )
            v = vector(operands[0 if load else 1])
            a, x = addr(operands[1 if load else 0])
            need(len(v) == int(m[4] or "1"), s)
            size = int(m[5]) // 8
            width = size * len(v)
            need(width <= 16, s)
            kind = {"global": "", "shared": "Shared", "local": "Local", "param": ""}[
                space
            ] + ("Load" if load else "Store")
            if space == "param":
                kind = "Move"
            return make(
                kind,
                space.title() + ("Read" if load else "Write") + str(size),
                v if load else [],
                [a] + ([] if load else v),
                width,
                x,
            )
        raise ValueError("unknown PTX instruction " + s)

    def emit(self, out):
        name = "program"
        out.write(
            "// Generated by decode.py. Include after replay.h.\nnamespace emu::ptx_trace {\n"
        )
        out.write(f"static constexpr Op code_{name}[]={{\n")
        for k, action, d, a, n, x in self.ops:
            src = [i if 4 < i < self.start else 0 for i in a]
            out.write(
                "{Act::%s,{%s,%d,{%s},{%s}},{%s},%d,%d,%d},\n"
                % (
                    action,
                    k,
                    0 if k == "Move" else n,
                    ",".join(map(str, d)),
                    ",".join(map(str, src)),
                    ",".join(map(str, a)),
                    x,
                    n,
                    len(d),
                )
            )
        out.write("};\n")
        out.write(
            f"static const Kernel {name}{{{self.next},{self.shared},{self.local},{self.arg_size},{self.maxntid},{int(self.dynamic)},\n"
        )
        out.write("{" + ",".join("{%d,%d}" % p for p in self.params) + "},\n")
        out.write(
            "{"
            + ",".join("{%d,%dULL}" % (i, v) for v, i in self.const.items())
            + "},\n"
        )
        out.write(
            f'vector<Op>(std::begin(code_{name}),std::end(code_{name})), "{self.digest}"}};\n'
        )
        out.write("}  // namespace emu::ptx_trace\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--entry", required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ")
    try:
        entry = select(args.input.read_text(), args.entry)
        out = io.StringIO()
        entry.emit(out)
    except ValueError as err:
        parser.error(str(err))
    args.output.write_text(out.getvalue())


if __name__ == "__main__":
    main()

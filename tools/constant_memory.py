# SPDX-License-Identifier: Apache-2.0
"""Tells the emulator which variables are `__constant__` and which parameters `__grid_constant__`, with the source as it is.

    g++ ... -include nvcc.h -DCUDA_EMU_MARK_CONSTANTS -E -P kernel.cpp -o kernel.ii     # it includes the .cu file
    python3 -IB tools/constant_memory.py kernel.ii -o marked.ii
    g++ ... -c marked.ii

For g++ both words mean nothing. The first step leaves a mark for each, and this makes of it an object behind the variable, or at the start of the kernel, that says where it is and how large.
A mark that it cannot follow is refused, with the line: in a class or a function, on a template, on a declaration without a name, or on something else than a parameter of a kernel."""
import argparse, pathlib, re, sys

CONSTANT, GRID = "__cuda_emu_constant__", "__cuda_emu_grid_constant__"
TOKEN = re.compile(r'(?:u8|[uUL])?R"(?P<d>[^()\\\s]*)\((?:.|\n)*?\)(?P=d)"|(?:u8|[uUL])?"(?:\\.|[^"\\\n])*"|(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_$][\w$]*|\.?\d(?:[eEpP][+-]|\'(?=\w)|[\w.])*|^[ \t]*#[^\n]*|[^\s]', re.M)
OPEN, CLOSE = {"(": ")", "[": "]", "{": "}"}, set(")]}")
NOT_A_NAME = set("const volatile static extern inline constexpr unsigned signed int char short long float double bool auto struct class union enum typename void __restrict __restrict__ restrict".split())


class Refused(Exception): pass


class Source:
    def __init__(self, text):
        self.text = text; self.tokens = [(m[0], m.start(), m.end()) for m in TOKEN.finditer(text) if not m[0].lstrip().startswith("#")]
        self.at, self.out, self.variables, self.partner, self.parent = [t[0] for t in self.tokens], [], [], {}, []
        stack = []
        for i, t in enumerate(self.at):
            if t in CLOSE:
                if not stack or OPEN[self.at[stack[-1]]] != t: raise Refused(f"{self.line(i)}: brackets that do not match")
                j = stack.pop(); self.partner[i], self.partner[j] = j, i
            self.parent.append(stack[-1] if stack else None)
            if t in OPEN: stack.append(i)
        if stack: raise Refused("brackets that do not match")

    def line(self, i): return f"line {self.text.count(chr(10), 0, self.tokens[i][1]) + 1}"
    def drop(self, i): self.out.append((self.tokens[i][1], self.tokens[i][2], ""))
    def after(self, i, text): self.out.append((self.tokens[i][2], self.tokens[i][2], text))

    def pieces(self, first, last):
        """The tokens first … last - 1 cut at the commas that are in no brackets, also in no <>"""
        cut, angle, i = [[]], 0, first
        while i < last:
            t = self.at[i]
            if t == "," and not angle: cut.append([]); i += 1; continue
            if t == "<" and cut[-1] and re.match(r"[A-Za-z_]", self.at[cut[-1][-1]]): angle += 1
            elif t == ">" and angle: angle -= 1
            if not angle and t != ">": cut[-1].append(i)
            i = self.partner[i] + 1 if t in OPEN else i + 1
        return cut

    def name(self, piece):
        """The last word in front of an initializer or a bound"""
        name = None
        for i in piece:
            t = self.at[i]
            if t in "={" or (t == "[" and name and self.at[i + 1] != "["): break
            if t == ":" and self.at[i + 1] != ":" and self.at[i - 1] != ":": break
            if re.match(r"[A-Za-z_$]", t) and t not in NOT_A_NAME and t not in (CONSTANT, GRID) and self.at[i + 1] != "(": name = t
        return name

    def named(self, home):
        """The words of the namespace that this { opens, or None"""
        j = home - 1
        while j >= 0 and self.at[j] not in ";{}()" and self.at[j] != "namespace": j -= 1
        return [t for t in self.at[j + 1:home] if re.match(r"[A-Za-z_]", t)] or ["(unnamed)"] if self.at[home] == "{" and j >= 0 and self.at[j] == "namespace" else None

    def constant(self, i):
        home, path = self.parent[i], []
        while home is not None:  # only a namespace, or extern "C"
            words = self.named(home); path = (words or []) + path
            if words is None and not (self.at[home] == "{" and self.at[home - 1] in ('"C"', '"C++"') and self.at[home - 2] == "extern"): raise Refused(f"{self.line(i)}: a __constant__ variable in a class, a function or a list")
            home = self.parent[home]
        first = i
        while first and self.at[first - 1] not in (";", "{", "}"): first -= 1
        last = i
        while last < len(self.at) and self.at[last] != ";": last = self.partner[last] + 1 if self.at[last] in OPEN else last + 1
        if last >= len(self.at) or "template" in self.at[first:last]: raise Refused(f"{self.line(i)}: a __constant__ variable that is a template or has no end")
        self.drop(i)
        if "extern" in self.at[first:last] and "=" not in self.at[first:last] and self.at[first + 1] != '"C"': return
        for piece in self.pieces(first, last):
            name = self.name(piece)
            if not name: raise Refused(f"{self.line(i)}: a __constant__ variable without a name")
            self.variables.append((last, name, path))

    def kernel(self, start, marks):
        end = self.partner[start]; behind = self.at[end + 1] if end + 1 < len(self.at) else ""
        for i in marks: self.drop(i)
        if behind == ";": return
        if self.at[start] != "(" or behind != "{": raise Refused(f"{self.line(marks[0])}: __grid_constant__ on something else than a parameter of a kernel")
        items = []
        for piece in self.pieces(start + 1, end):
            name, grid = self.name(piece), any(i in marks for i in piece)
            if not name: raise Refused(f"{self.line(marks[0])}: a kernel with a __grid_constant__ parameter needs a name for each parameter in front of it")
            items.append(f"{{__builtin_addressof({name}), sizeof({name}), __alignof__({name}), {str(grid).lower()}}}"); marks = [i for i in marks if i not in piece]
            if not marks: break
        self.after(end + 1, f" const ::emu::Parameters cuda_emu_parameters({{{', '.join(items)}}});")

    def places(self):
        """nvcc 13.5 puts those of no namespace first, and then one namespace after the other, as they first come in the file: the ones inside it, and then its own."""
        root = {}
        for i, t in enumerate(self.at):
            if t != "{" or not (words := self.named(i)): continue
            at, path = self.parent[i], words
            while at is not None: path = (self.named(at) or []) + path; at = self.parent[at]
            here = root
            for w in path: here = here.setdefault(w, {})
        order = [[]]
        def walk(tree, path):
            for name, inside in tree.items(): walk(inside, path + [name]); order.append(path + [name])
        walk(root, [])
        rank = {tuple(p): n for n, p in enumerate(order)}
        by_place = sorted(range(len(self.variables)), key=lambda v: (rank[tuple(self.variables[v][2])], v))
        for n, (last, name, _) in enumerate(self.variables):
            self.after(last, f" static const ::emu::ConstantVariable cuda_emu_constant_{n}(__builtin_addressof({name}), sizeof({name}), __alignof__({name}), {by_place.index(n)}, {len(self.variables)});")

    def marked(self):
        kernels = {}
        for i, t in enumerate(self.at):
            if t == CONSTANT: self.constant(i)
            if t == GRID:
                if self.parent[i] is None: raise Refused(f"{self.line(i)}: __grid_constant__ on something else than a parameter of a kernel")
                kernels.setdefault(self.parent[i], []).append(i)
        for start, marks in kernels.items(): self.kernel(start, marks)
        self.places()
        text, at = [], 0
        for a, b, new in sorted(self.out, key=lambda e: e[:2]): text += [self.text[at:a], new]; at = b
        return "".join(text) + self.text[at:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=pathlib.Path); p.add_argument("-o", dest="output", type=pathlib.Path, required=True); a = p.parse_args()
    try: text = Source(a.input.read_text()).marked()
    except Refused as e: sys.exit(f"{a.input}: {e}")
    a.output.write_text(text)


if __name__ == "__main__": main()

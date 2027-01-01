#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Makes C++ for the emulator of a whole PTX module, as nvcc -ptx writes it. docs/PTX_MODULES.md says what holds.

    ptx_module.py kernels.ptx -o kernels.cpp

Registers become variables with their bits, branches become goto, and the plain instructions are lowered here. The others go as one statement each to tools/inline_ptx.py, which has them bit for
bit. What neither has stops the process when a kernel comes to it, and --strict refuses it."""
import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import inline_ptx  # noqa: E402

TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|0[fF][0-9a-fA-F]{8}|0[dD][0-9a-fA-F]{16}|\d+\.\d*(?:[eE][+-]?\d+)?|0[xX][0-9a-fA-F]+U?|\d+U?|[.%$_a-zA-Z][\w$]*(?:(?:\.|::)[\w$]+)*|\S')
WIDTH = {'b8': 1, 'u8': 1, 's8': 1, 'b16': 2, 'u16': 2, 's16': 2, 'f16': 2, 'bf16': 2, 'b32': 4, 'u32': 4, 's32': 4, 'f32': 4, 'f16x2': 4, 'b64': 8, 'u64': 8, 's64': 8, 'f64': 8, 'b128': 16}
WORD = {0: 'bool', 1: '::uint8_t', 2: '::uint16_t', 4: '::uint32_t', 8: '::uint64_t', 16: '::emu::ptx_module::Wide'}
SIGNED = {1: '::int8_t', 2: '::int16_t', 4: '::int32_t', 8: '::int64_t'}
KINDS = {1: 'b', 2: 'h', 4: 'rf', 8: 'ld', 16: 'q'}
SPACES = ('global', 'shared', 'local', 'const', 'param')


class Refuse(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Refuse(message)


def name_of(symbol):
    """A name of PTX as one of C++"""
    return 'p_' + re.sub(r'\W', lambda m: f'_{ord(m[0]):x}_', symbol)


class Variable:
    def __init__(self, space, name, unit, count, align, values):
        self.space, self.name, self.unit, self.count, self.align, self.values = space, name, unit, count, align, values
        self.original = name

    @property
    def size(self):
        return self.unit * max(self.count, 0)


class Function:
    def __init__(self, entry, name):
        self.entry, self.name = entry, name
        self.results, self.params, self.registers, self.variables, self.body = [], [], {}, {}, []
        self.calls, self.uses = set(), set()
        self.limits, self.defined = {}, False
        self.prototypes = {}  # label: (sizes of the results, sizes of the parameters) of a .callprototype


class Module:
    def __init__(self, text):
        text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
        text = re.sub(r'//[^\n]*', '', text)
        text = re.sub(r'(?m)^\s*\.(?:loc|file)\b[^\n]*', '', text)
        text = re.sub(r'(?m)^\s*#.*$', '', text)
        self.t = TOKEN.findall(text)
        self.i = 0
        self.variables, self.functions = {}, {}
        self.read()

    # -- reading ---------------------------------------------------------------------------------------------------------------------------------------
    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ''

    def take(self, want=None):
        t = self.peek()
        need(t and (want is None or t == want), f'{want or "more"} expected, and there is {t or "the end"}')
        self.i += 1
        return t

    def until(self, end):
        out = []
        while self.peek() != end:
            out.append(self.take())
        self.take()
        return out

    def read(self):
        linkage = set()
        while self.i < len(self.t):
            t = self.take()
            if t in ('.version', '.address_size'):
                value = self.take()
                need(t != '.address_size' or value == '64', 'only modules with addresses of 64 bits')
            elif t == '.target':
                self.take()
                while self.peek() == ',':
                    self.take(), self.take()
            elif t in ('.visible', '.extern', '.weak', '.common'):
                linkage.add(t)
            elif t in ('.global', '.const', '.shared'):
                for v in self.declaration(t[1:]):
                    v.extern = '.extern' in linkage
                    self.variables[v.name] = v
                linkage = set()
            elif t in ('.entry', '.func'):
                self.function(t == '.entry')
                linkage = set()
            elif t == '.section':
                self.until('{')
                self.skip()
            elif t in ('.pragma', '.alias'):
                need(t != '.alias', '.alias')
                self.until(';')
            elif t == ';':
                pass
            else:
                raise Refuse(f'{t} in the module')

    def skip(self):
        depth = 1
        while depth:
            t = self.take()
            depth += (t == '{') - (t == '}')

    def declaration(self, space):
        """One or more variables behind .global and its like"""
        align, unit = None, None
        while self.peek().startswith('.'):
            t = self.take()
            if t == '.align':
                align = int(self.take())
            elif t == '.attribute':
                self.take('(')
                self.until(')')
            elif t in ('.texref', '.samplerref', '.surfref'):
                raise Refuse(f'{t}: references of textures')
            else:
                need(t[1:] in WIDTH, f'{t} as a type')
                unit = WIDTH[t[1:]]
        need(unit, 'a variable without a type')
        out = []
        while True:
            name, count = self.take(), 1
            if self.peek() == '<':  # %r<9>
                self.take()
                n = int(self.take())
                self.take('>')
                out.append(Variable(space, name, unit, n, align or unit, None))
            else:
                while self.peek() == '[':
                    self.take()
                    count = count * (int(self.take(), 0) if self.peek() != ']' else 0)
                    self.take(']')
                values = None
                if self.peek() == '=':
                    self.take()
                    values = self.values()
                if not count and values:
                    count = len(values)
                out.append(Variable(space, name, unit, count, align or unit, values))
            if self.peek() != ',':
                break
            self.take()
        self.take(';')
        return out

    def values(self):
        out, depth, word = [], 0, []
        while True:
            t = self.peek()
            if t == ';' and not depth:
                break
            self.take()
            if t in '{}':
                depth += 1 if t == '{' else -1
            if t in ('{', '}', ','):
                if word:
                    out.append(''.join(word))
                word = []
            else:
                word.append(t)
        return out + ([''.join(word)] if word else [])

    def parameters(self):
        """( .param .align 8 .b8 name[16], ... )"""
        out = []
        self.take('(')
        while self.peek() != ')':
            t = self.take()
            if t == ',':
                continue
            need(t in ('.param', '.reg'), f'{t} as a parameter')
            align, unit, count, pointed = None, None, 1, False
            while self.peek().startswith('.'):
                a = self.take()
                if a == '.align':  # behind .ptr it is that of the memory
                    n = int(self.take())
                    align = align if pointed else n
                elif a in ('.ptr', '.global', '.shared', '.local', '.const'):
                    pointed |= a == '.ptr'
                else:
                    need(a[1:] in WIDTH or a == '.pred', f'{a} as a type')
                    unit = WIDTH.get(a[1:], 1)
            name = self.take()
            if self.peek() == '[':
                self.take()
                count = int(self.take(), 0) if self.peek() != ']' else 0
                self.take(']')
            out.append(Variable('param', name, unit, count, align or unit, None))
        self.take(')')
        return out

    def function(self, entry):
        f = Function(entry, None)
        if self.peek() == '(':
            f.results = self.parameters()
        f.name = self.take()
        if self.peek() == '(':
            f.params = self.parameters()
        while self.peek() not in ('{', ';'):
            t = self.take()
            if t in ('.maxntid', '.reqntid', '.minnctapersm', '.maxnctapersm', '.maxnreg', '.reqnctapercluster', '.maxclusterrank', '.language'):
                value = [self.take()]
                while self.peek() == ',':
                    self.take()
                    value.append(self.take())
                f.limits[t[1:]] = value
            elif t == '.pragma':
                self.until(';')
            else:
                need(t in ('.noreturn', '.blocksareclusters', '.explicitcluster'), f'{t} at a function')
                f.limits[t[1:]] = True
        if self.take() == '{':
            f.defined = True
            self.block(f, {})
        if f.defined or f.name not in self.functions:
            self.functions[f.name] = f

    def block(self, f, outer):
        """The body between braces. Names in an inner block may be there again in another one, so each gets its own"""
        names = dict(outer)
        while True:
            t = self.take()
            if t == '}':
                return
            if t == '{':
                self.block(f, names)
            elif t == ';':
                pass
            elif t == '.reg':
                for v in self.declaration_registers():
                    unique = f'{v[0]}_{len(f.registers)}' if v[0] in f.registers else v[0]
                    names[v[0]] = unique
                    f.registers[unique] = v[1]
            elif t in ('.local', '.shared', '.param', '.const', '.global'):
                for v in self.declaration(t[1:]):
                    unique = f'{f.name} {v.name} {len(f.variables)}' if t in ('.shared', '.const', '.global') else f'{v.name}_{len(f.variables)}' if v.name in f.variables else v.name
                    v.original = v.name
                    names[v.name] = unique
                    v.name = unique
                    f.variables[unique] = v
            elif t == '.pragma':
                self.until(';')
            elif t.startswith('.'):
                need(t in ('.branchtargets', '.callprototype', '.calltargets'), f'{t} in a function')
                self.until(';')
            elif self.peek() == ':':
                self.take()
                if self.peek() in ('.branchtargets', '.calltargets'):
                    kind = self.take()
                    f.body.append(('targets', t, [x for x in self.until(';') if x != ',']))
                elif self.peek() == '.callprototype':
                    self.take()
                    results = self.parameters() if self.peek() == '(' else []
                    self.take('_')
                    params = self.parameters() if self.peek() == '(' else []
                    if self.peek() == '.noreturn':
                        self.take()
                    self.take(';')
                    f.prototypes[t] = ([x.size for x in results], [x.size for x in params])
                else:
                    f.body.append(('label', t))
            else:
                guard = None
                if t == '@':
                    guard = self.take()
                    if guard == '!':
                        guard = '!' + self.take()
                    t = self.take()
                words = [names.get(x, x) for x in self.until(';')]
                f.body.append(('do', guard if not guard else ('!' if guard[0] == '!' else '') + names.get(guard.lstrip('!'), guard.lstrip('!')), t, words))

    def declaration_registers(self):
        t = self.take()
        need(t == '.pred' or t[1:] in WIDTH, f'{t} as a register')
        width = WIDTH.get(t[1:], 0)
        while True:
            name = self.take()
            if self.peek() == '<':
                self.take()
                n = int(self.take())
                self.take('>')
                for i in range(n):
                    yield f'{name}{i}', width
            else:
                yield name, width
            if self.take() == ';':
                return


def split(words):
    """The operands between the commas that stand outside of brackets"""
    out, depth = [[]], 0
    for w in words:
        depth += (w in '[{(') - (w in ']})')
        if w == ',' and not depth:
            out.append([])
        else:
            out[-1].append(w)
    return out if out != [[]] else []


# -- a * b + c as ptxas makes it ----------------------------------------------------------------------------------------------------------------------
PURE = {'mov', 'add', 'sub', 'mul', 'mad', 'fma', 'neg', 'abs', 'min', 'max', 'cvt', 'cvta', 'setp', 'set', 'selp', 'slct', 'and', 'or', 'xor', 'not', 'cnot', 'shl', 'shr', 'shf', 'ld', 'bfe', 'bfi', 'div', 'rem', 'rcp',
        'sqrt', 'rsqrt', 'ex2', 'lg2', 'sin', 'cos', 'tanh', 'copysign', 'clz', 'popc', 'brev', 'bfind', 'lea', 'prmt', 'testp', 'isspacep', 'addc', 'subc', 'madc', 'sad', 'fns', 'szext', 'bmsk'}
SIGN = {'f32': ('b32', '0x80000000'), 'f64': ('b64', '0x8000000000000000'), 'f16': ('b16', '0x8000'), 'bf16': ('b16', '0x8000'), 'f16x2': ('b32', '0x80008000'), 'bf16x2': ('b32', '0x80008000')}


def leaves_block(op):
    """ptxas makes several blocks of these: with a rounding mode they have a slow path, and the others a loop or a wait"""
    p = op.split('.')
    if p[0] in ('div', 'rcp', 'sqrt', 'rsqrt', 'rem'):
        return p[-1] in ('u64', 's64') or p[-1] in ('f32', 'f64') and bool({'rn', 'rz', 'rm', 'rp'} & set(p)) or op == 'rsqrt.approx.f64'
    return p[0] in ('call', 'pmevent') or p[0] in ('membar', 'fence') and 'warp' not in p


def fuse(f):
    """A mul and an add or sub of its product become one fma, as in ptxas. All of this was asked of ptxas 13.5 with small kernels (docs/PTX_MODULES.md): neither has a rounding mode, all uses of the product are such adds
    in its block. Returns how many adds, and the products that go around a loop to an add: there it depends on how often ptxas unrolls the loop."""
    body = f.body
    def plain(op, heads):
        p = op.split('.')
        return p[0] in heads and p[-1] in SIGN and set(p[1:-1]) <= ({'ftz', 'sat'} if p[-1] == 'f32' and 'mul' not in heads else {'ftz'} if p[-1] == 'f32' else set())
    if not any(x[0] == 'do' and plain(x[2], ('mul',)) for x in body):
        return 0, 0
    # Where blocks begin
    branches = collections.defaultdict(list)
    for i, x in enumerate(body):
        if x[0] == 'targets':
            for t in x[2]:
                branches[t] += [-1, -1]
        elif x[0] == 'do' and x[2].split('.')[0] == 'bra':
            branches[x[3][0]].append(i if not x[1] else -1)
    start, blocks, place = 0, [], {}
    ends = lambda x: x[0] == 'do' and (x[2].split('.')[0] in ('bra', 'brx', 'ret', 'exit', 'trap') or leaves_block(x[2]) or bool(x[1]) and (x[2].split('.')[0] not in PURE or x[2].split('.')[0] == 'ld'))
    for i, x in enumerate(body):
        merged = x[0] == 'label' and (not branches[x[1]] or branches[x[1]] == [i - 1])
        if i > start and (x[0] == 'label' and not merged or ends(body[i - 1]) and not merged):
            blocks.append((start, i))
            start = i
        if x[0] == 'label':
            place[x[1]] = len(blocks)
    blocks.append((start, len(body)))
    # What each statement reads and writes, as sets of bits
    number = {r: 1 << i for i, r in enumerate(f.registers)}
    reads, writes, dead_if = [0] * len(body), [0] * len(body), [False] * len(body)
    for i, x in enumerate(body):
        if x[0] != 'do':
            continue
        _, guard, op, words = x
        head = op.split('.')[0]
        args = split(words)
        got = 0
        if head in PURE and args:
            for w in args[0]:
                got |= number.get(w, 0)
            rest = args[1:]
        elif head == 'call' and args and args[0][0] == '(':
            rest = args
        elif head in ('st', 'red', 'bra', 'ret', 'call', 'sust') or not args:
            rest = args
        else:  # its result may be the first operand
            rest = args
        for a in rest:
            for w in a:
                reads[i] |= number.get(w, 0)
        if guard:
            reads[i] |= number.get(guard.lstrip('!'), 0) | got  # what was there may stay
        writes[i], dead_if[i] = got, head in PURE and got != 0
    after = []
    for b, (s, e) in enumerate(blocks):
        last = body[e - 1]
        to = set()
        if last[0] == 'do' and last[2].split('.')[0] == 'bra':
            to.add(place.get(last[3][0], b))
        elif last[0] == 'do' and last[2].split('.')[0] == 'brx':
            to |= {place[t] for x in body if x[0] == 'targets' for t in x[2] if t in place}
        if not (last[0] == 'do' and not last[1] and last[2].split('.')[0] in ('bra', 'brx', 'ret', 'exit', 'trap')) and b + 1 < len(blocks):
            to.add(b + 1)
        after.append(to)
    live_in, live_out, dead = [0] * len(blocks), [0] * len(blocks), [False] * len(body)
    changed = True
    while changed:
        changed = False
        for b in range(len(blocks) - 1, -1, -1):
            live = 0
            for t in after[b]:
                live |= live_in[t]
            live_out[b] = live
            for i in range(blocks[b][1] - 1, blocks[b][0] - 1, -1):
                if dead_if[i] and not writes[i] & live:
                    dead[i] = True
                    continue
                dead[i] = False
                live = (live if body[i][0] == 'do' and body[i][1] else live & ~writes[i]) | reads[i]
            if live != live_in[b]:
                live_in[b], changed = live, True
    # The products and their uses
    uses, wrong, order, carried = collections.defaultdict(list), set(), [], 0
    at_end = []
    for b, (s, e) in enumerate(blocks):
        value = {}  # register: (the statement of its mul, negated)
        for i in range(s, e):
            if body[i][0] != 'do' or dead[i]:
                continue
            _, guard, op, words = body[i]
            p, args = op.split('.'), split(words)
            has = lambda a: value.get(a[0]) if len(a) == 1 else None
            if guard and p[0] == 'mov' and len(args) == 2 and has(args[0]) and has(args[0]) == has(args[1]):
                continue
            if guard and args and has(args[0]):  # what was there may stay
                wrong.add(has(args[0])[0])
            result = None
            if plain(op, ('add', 'sub')) and len(args) == 3 and (has(args[1]) or has(args[2])):
                pair = [has(args[1]), has(args[2])]
                if pair[0] and pair[1] and pair[0][0] == pair[1][0]:
                    wrong.add(pair[0][0])
                    pair = [None, None]
                for k, product in enumerate(pair):
                    if product and body[product[0]][2].split('.')[1:] == [w for w in p[1:] if w != 'sat']:
                        uses[product[0]].append((i, k))
                    elif product:
                        wrong.add(product[0])
                order.append((i, pair))
            else:
                alias = has(args[1]) if len(args) in (2, 3) else None
                if alias and not guard:
                    of = body[alias[0]][2].split('.')
                    if len(args) == 2 and p[0] == 'mov' and WIDTH.get(p[-1]) == WIDTH[SIGN[of[-1]][0]]:
                        result = alias
                    elif len(args) == 2 and p[0] == 'neg' and p[-1] == of[-1] and set(p[1:-1]) <= set(of[1:-1]):
                        result = (alias[0], not alias[1])
                    elif len(args) == 3 and op == f'xor.{SIGN[of[-1]][0]}' and args[2] in (['0x' + SIGN[of[-1]][1][2:]], ['-', '2147483648'], ['-2147483648']):
                        result = (alias[0], not alias[1])
                if not result:
                    for r, product in value.items():
                        if number[r] & reads[i]:
                            wrong.add(product[0])
            for r in [r for r in value if number[r] & writes[i]]:
                del value[r]
            if not dead_if[i]:  # it may write what it names
                for w in words:
                    value.pop(w, None)
            if plain(op, ('mul',)) and not guard and len(args) == 3 and args[0][0] in number:
                value[args[0][0]] = (i, False)
            elif result and args[0][0] in number:
                value[args[0][0]] = result
        for r, product in value.items():
            if number[r] & live_out[b]:
                wrong.add(product[0])
        at_end.append({r for r in value if number[r] & live_out[b]})
    for b, to in enumerate(after):
        for t in (t for t in to if t <= b):
            left = set(at_end[b])
            for i in range(*blocks[t]):
                if body[i][0] == 'do' and plain(body[i][2], ('add', 'sub')):
                    carried += bool(left & {a[0] for a in split(body[i][3])[1:] if len(a) == 1})
                left -= {r for r in left if number[r] & writes[i]}
    # First the products that one add uses, and then the others in the order of the adds: a product with an add that has become an fma of another product stays for the adds that are left. The first operand goes first
    taken, addend = {}, set(wrong)
    for alone in (True, False):
        for i, pair in order:
            for k, product in enumerate(pair):
                if product and i not in taken and product[0] not in addend and (not alone or len(uses[product[0]]) == 1):
                    taken[i] = (k, *product)
                    addend |= {other[0] for other in pair if other and other is not product}
                    break
    fresh = lambda name, ty: f.registers.setdefault(name, WIDTH[SIGN[ty][0]]) and name
    out = []
    kept = {m for _, m, _ in taken.values()}
    for i, x in enumerate(body):
        if i in kept:
            ty = x[2].split('.')[-1]
            for k, a in enumerate(split(x[3])[1:]):
                out.append(('do', None, f'mov.{SIGN[ty][0]}', [fresh(f'%fused{i}_{k}', ty), ',', *a]))
        if i not in taken:
            out.append(x)
            continue
        k, m, negated = taken[i]
        _, guard, op, words = x
        p, args = op.split('.'), split(words)
        ty, (word, sign) = p[-1], SIGN[p[-1]]
        minus = [negated != (p[0] == 'sub' and k == 1), p[0] == 'sub' and k == 0]
        terms = [[f'%fused{m}_0'], args[2 - k]]
        for n, flip in enumerate(minus):
            if flip:
                name = fresh(f'%minus{i}_{n}', ty)
                out += [('do', None, f'mov.{word}', [name, ',', *terms[n]]), ('do', None, f'xor.{word}', [name, ',', name, ',', sign])]
                terms[n] = [name]
        out.append(('do', guard, '.'.join(['fma', 'rn', *p[1:]]), [*args[0], ',', *terms[0], ',', f'%fused{m}_1', ',', *terms[1]]))
    f.body = out
    return len(taken), carried


TIMES = {'is_explicit_cluster': '::emu::bulk::here().given', 'current_graph_exec': '::emu::ptx_module::current_graph()', 'clock64': '::uint64_t(::emu::clock_cycles())', 'globaltimer': '::emu::ptx_module::global_time()', 'globaltimer_lo': '::uint32_t(::emu::ptx_module::global_time())',
         'globaltimer_hi': '::uint32_t(::emu::ptx_module::global_time() >> 32)', 'envreg1': '::uint32_t(::uint64_t(::uintptr_t(::emu::ptx_module::workspace)) >> 32)',
         'envreg2': '::uint32_t(::uint64_t(::uintptr_t(::emu::ptx_module::workspace)))'}
SPECIAL = {name[2:]: value for name, value in inline_ptx.SPECIAL.items()}
COMPARE = {'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'lo': '<', 'ls': '<=', 'hi': '>', 'hs': '>='}
ORDERED = {'eq': 'a == b', 'ne': 'a < b || a > b', 'lt': 'a < b', 'le': 'a <= b', 'gt': 'a > b', 'ge': 'a >= b', 'equ': '!(a < b || a > b)', 'neu': 'a != b', 'ltu': '!(a >= b)', 'leu': '!(a > b)', 'gtu': '!(a <= b)',
           'geu': '!(a < b)', 'num': 'a == a && b == b', 'nan': 'a != a || b != b'}


class Writer:
    trials = {}

    def __init__(self, module, function, offsets):
        self.m, self.f, self.offsets = module, function, offsets
        self.report = collections.Counter()
        self.refused, self.reasons = collections.Counter(), {}

    # -- operands --------------------------------------------------------------------------------------------------------------------------------------
    def register(self, t):
        return t if t in self.f.registers else None

    def address_of(self, symbol):
        """The address of a name, in the space that it is in"""
        v = self.f.variables.get(symbol) or self.m.variables.get(symbol)
        if v:
            self.f.uses.add(symbol)
            if v.space == 'shared':
                return f'::emu::ptx_module::shared_name({self.offsets(symbol)})'
            return f'::uint64_t(::uintptr_t({name_of(symbol)}))'
        for i, p in enumerate(self.f.params):
            if p.name == symbol:
                return f'::uint64_t(::uintptr_t(parameter[{i}]))'
        for p in self.f.results:
            if p.name == symbol:
                return '::uint64_t(::uintptr_t(result))'
        if symbol in self.m.functions:
            self.f.calls.add(symbol)
            return f'::uint64_t(::uintptr_t(&{name_of(symbol)}))'
        raise Refuse(f'{symbol}: a name that is not known')

    def number(self, t):
        if re.fullmatch(r'0[fF][0-9a-fA-F]{8}', t):
            return int(t[2:], 16), 4
        if re.fullmatch(r'0[dD][0-9a-fA-F]{16}', t):
            return int(t[2:], 16), 8
        if re.fullmatch(r'(?:0[xX][0-9a-fA-F]+|\d+)U?', t):
            t = t.rstrip('U')
            return int(t, 8 if re.fullmatch(r'0[0-7]+', t) else 0), None
        return None

    def value(self, words, width, floating=False):
        """An operand as the bits of a word"""
        if len(words) == 2 and words[0] in '-!' and self.register(words[1]) is None:
            n = self.number(words[1])
            need(n, f'{"".join(words)} as an operand')
            v = -n[0] if words[0] == '-' else int(not n[0])
            return f'{WORD[width]}({v & (1 << 8 * width) - 1 if width else int(bool(v))}ull)' if width < 16 else f'{WORD[16]}(__int128({v}))'
        if len(words) == 2 and words[0] == '!':
            return f'!{name_of(words[1])}'
        if words[0] == 'generic':
            return f'::emu::ptx_module::generic({self.address_of(words[2])}, {str((self.f.variables.get(words[2]) or self.m.variables.get(words[2])).space == "shared").lower()})'
        if len(words) == 4 and words[1] == '+' and words[2] == '-':
            words = [words[0], '-', words[3]]
        if len(words) == 3 and words[1] in '+-':
            return f'({self.value(words[:1], width)} {words[1]} {self.value(words[2:], width)})'
        need(len(words) == 1, f'{" ".join(words)} as an operand')
        t = words[0]
        if self.register(t) is not None:
            return name_of(t)
        n = self.number(t)
        if n:
            if width == 0:
                return str(bool(n[0])).lower()
            return f'{WORD[width]}({n[0] & (1 << 8 * width) - 1}ull)'
        if t.startswith('%'):
            special = TIMES.get(t[1:]) or SPECIAL.get(t[1:])  # a module's own first: the workspace of a cooperative launch, its graph and the time that lanes slept
            need(special, f'{t}: a register that is not there')
            return f'{WORD[width]}({special})'
        return self.address_of(t)

    def bits(self, words, width):
        """An operand cut or widened to a word"""
        reg = self.register(words[0]) if len(words) == 1 else None
        text = self.value(words, width)
        return f'{WORD[width]}({text})' if reg is None or self.f.registers[reg] != width else text

    def number_in(self, words, ty):
        """An operand as a number of its type"""
        width = WIDTH[ty]
        text = self.bits(words, width)
        if ty == 'f32':
            return f'::emu::bits<float>({text})'
        if ty == 'f64':
            return f'::emu::bits<double>({text})'
        return f'{SIGNED[width]}({text})' if ty[0] == 's' else text

    def target(self, words):
        need(len(words) == 1 and (self.register(words[0]) is not None or words[0] == '_'), f'{" ".join(words)} as a result')
        return None if words[0] == '_' else name_of(words[0])

    def place(self, words, space):
        """The pointer of the host for [address]"""
        need(words[0] == '[' and words[-1] == ']', 'an address in brackets')
        inner = words[1:-1]
        offset = 0
        if len(inner) >= 3 and inner[1] == '+':
            text = ''.join(inner[2:])
            offset, inner = int(text.rstrip('U'), 0), inner[:1]
        elif len(inner) == 3 and inner[1] == '-':
            offset, inner = -int(inner[2], 0), inner[:1]
        need(len(inner) == 1, f'{" ".join(words)} as an address')
        t = inner[0]
        if self.register(t) is None and not self.number(t):
            local = self.f.variables.get(t)
            if not (local or self.m.variables.get(t)) or space == 'param' or (local and local.space == 'param'):
                for i, p in enumerate(self.f.params):
                    if p.name == t:
                        return f'(parameter[{i}] + {offset})'
                for p in self.f.results:
                    if p.name == t:
                        return f'(result + {offset})'
                need(local, f'{t}: a name that is not known')
                return f'({name_of(t)} + {offset})'
        base = self.value(inner, 4 if space == 'shared' and (self.register(t) is None or self.f.registers[t] == 4) else 8)
        if space == 'shared' or (self.register(t) is not None and self.f.registers[t] == 4 and space not in ('const', 'local')):
            need(space == 'shared', 'an address of 32 bits outside of shared memory')
            return f'::emu::ptx_module::shared_place({base}, {offset})'
        return f'::emu::ptx_module::place({base}, {offset})'

    # -- instructions ----------------------------------------------------------------------------------------------------------------------------------
    def plain(self, op, args):
        """The lines for an instruction that is lowered here, or None"""
        p = op.split('.')
        head, ty = p[0], p[-1]
        W = WIDTH.get(ty)
        out = lambda i, expr: [f'{self.target(args[i])} = {expr};'] if self.target(args[i]) else [f'(void)({expr});']
        if head == 'mov':
            if ty == 'pred':
                return out(0, self.value(args[1], 0))
            if args[1][0] == '{' or args[0][0] == '{':
                need(ty == 'b128' or ty in ('b32', 'b64', 'b16'), op)
                if args[0][0] == '{':  # a word into its halves
                    parts = [x[0] for x in split(args[0][1:-1])]
                    half = W // len(parts)
                    return [f'if (true) {{ const auto word = {self.bits(args[1], W)};' + ''.join(f' {name_of(x)} = {WORD[half]}(word >> {8 * half * i});' for i, x in enumerate(parts) if x != '_') + ' }']
                parts = split(args[1][1:-1])
                half = W // len(parts)
                return out(0, ' | '.join(f'{WORD[W]}({WORD[W]}({self.bits(x, half)}) << {8 * half * i})' for i, x in enumerate(parts)))
            return out(0, self.bits(args[1], self.f.registers.get(args[0][0], W)))
        if head == 'cvta':
            p = [x.replace('shared::cluster', 'shared').replace('shared::cta', 'shared') for x in p]  # the number of a place in another block names that block
        if head == 'cvta' and p[1] != 'to' and len(p) in (3, 4) and p[1] in SPACES:
            value = self.value(args[1], 8)
            return out(0, f'::emu::ptx_module::generic({value}, true)' if p[1] == 'shared' else f'::uint64_t({value})')
        if head == 'cvta' and p[1] == 'to' and len(p) == 4 and p[2] in SPACES:
            value = self.value(args[1], 8)
            return out(0, f'::uint64_t(::__cvta_generic_to_shared(::emu::ptx_module::place({value}, 0)))' if p[2] == 'shared' else f'::uint64_t({value})')
        if head in ('mapa', 'getctarank') and p[1:2] == ['shared::cluster']:  # a 32-bit number, as every address of a shared variable here
            place = f'::emu::from_shared(::uint32_t({self.bits(args[1], W)}))'
            if head == 'getctarank':
                return out(0, f'::emu::cluster_rank_of({place})')
            return out(0, f'::__cvta_generic_to_shared(::emu::cluster_map({place}, {self.bits(args[2], 4)}))')
        if op == 'nanosleep.u32':
            return [f'(void)::emu::ptx_module::global_time({self.bits(args[0], 4)});']
        if op == 'activemask.b32':  # the lanes that wait at this place when no other can go on, as __activemask() of a C++ kernel. A GB10 may give fewer
            return out(0, '[] { static char here; return ::emu::active_mask(&here); }()')
        if op == 'cvt.rna.tf32.f32':
            return out(0, f'::emu::ptx_module::tf32({self.bits(args[1], 4)})')
        if head in ('and', 'or', 'xor', 'not') and len(p) == 2:
            sign = {'and': '&', 'or': '|', 'xor': '^'}.get(head)
            if ty == 'pred':
                return out(0, f'!{self.value(args[1], 0)}' if head == 'not' else f'bool({self.value(args[1], 0)} {sign} {self.value(args[2], 0)})')
            return out(0, f'{WORD[W]}(~{self.bits(args[1], W)})' if head == 'not' else f'{WORD[W]}({self.bits(args[1], W)} {sign} {self.bits(args[2], W)})')
        if head in ('shl', 'shr') and len(p) == 2:
            return out(0, f'::emu::ptx_module::{"left" if head == "shl" else "right"}({self.number_in(args[1], ty)}, {self.bits(args[2], 4)})')
        if ty[:1] in 'us' and W and W > 1:
            a = [self.number_in(x, ty) for x in args[1:]] if head in ('add', 'sub', 'mul', 'mad', 'div', 'rem', 'min', 'max', 'neg', 'abs') and not (p[1:2] == ['wide']) else []
            word, wide = WORD[W], WORD.get(2 * W)
            u = lambda x: f'{WORD[max(W, 4)]}({x})'  # no overflow of signed numbers, and none of short ones that became int
            if head in ('add', 'sub') and len(p) == 2:
                return out(0, f'{word}({u(a[0])} {"+" if head == "add" else "-"} {u(a[1])})')
            if head == 'neg' and len(p) == 2:
                return out(0, f'{word}(0u - {u(a[0])})')
            if head == 'abs' and len(p) == 2:
                return out(0, f'{word}({a[0]} < 0 ? 0u - {u(a[0])} : {u(a[0])})')
            if head in ('min', 'max') and len(p) == 2:
                return out(0, f'{word}({a[0]} {"<" if head == "min" else ">"} {a[1]} ? {a[0]} : {a[1]})')
            if head in ('div', 'rem') and len(p) == 2:
                return out(0, f'{word}(::emu::ptx_module::{"quotient" if head == "div" else "remainder"}({a[0]}, {a[1]}))')
            if head in ('mul', 'mad') and len(p) == 3 and p[1] in ('lo', 'hi', 'wide'):
                if p[1] == 'wide':
                    need(W < 8, op)
                    kind = wide if ty[0] == 'u' else SIGNED[2 * W]
                    product = f'{wide}({kind}({self.number_in(args[1], ty)}) * {kind}({self.number_in(args[2], ty)}))'
                    return out(0, product if head == 'mul' else f'{wide}({product} + {self.bits(args[3], 2 * W)})')
                if p[1] == 'lo':
                    product = f'{u(a[0])} * {u(a[1])}'
                else:
                    product = f'{word}(::emu::ptx_module::high({a[0]}, {a[1]}))'
                return out(0, f'{word}({product})' if head == 'mul' else f'{word}({product} + {u(a[2])})')
        if head == 'setp' and W:
            compare, both = p[1], p[2] if len(p) > 3 and p[2] in ('and', 'or', 'xor') else None
            need(len(p) == 3 + bool(both) + ('ftz' in p), op)
            if ty in ('f32', 'f64'):
                need(compare in ORDERED, op)
                kind, flush = ('float' if ty == 'f32' else 'double'), 'ftz' in p
                read = lambda x: f'::emu::ptx_module::flushed({self.number_in(x, ty)})' if flush else self.number_in(x, ty)
                value = f'[&] {{ const {kind} a = {read(args[1])}, b = {read(args[2])}; return bool({ORDERED[compare]}); }}()'
            else:
                need(compare in COMPARE and ty[0] in 'bus', op)
                value = f'({self.number_in(args[1], ty)} {COMPARE[compare]} {self.number_in(args[2], ty)})'
            results = [x for x in args[0] if x != '|']
            sign = {'and': '&&', 'or': '||', 'xor': '!='}.get(both)
            extra = self.value(args[3], 0) if both else None
            text = f'const bool yes = {value}, with = {extra or "true"};'
            lines = [f'{name_of(x)} = {v}{f" {sign} with" if both else ""};' for x, v in zip(results, ('yes', '!yes')) if x != '_']
            return ['{ ' + text + ' (void)with; ' + ' '.join(lines) + ' }']
        if head == 'selp' and len(p) == 2 and W:
            return out(0, f'{self.value(args[3], 0)} ? {self.bits(args[1], W)} : {self.bits(args[2], W)}')
        if head == 'cvt' and len(p) == 3 and p[1] in WIDTH and p[2] in WIDTH and p[1][0] in 'us' and p[2][0] in 'us':
            have = self.f.registers.get(args[0][0])
            kind = SIGNED[WIDTH[p[1]]] if p[1][0] == 's' else WORD[WIDTH[p[1]]]
            wide = f'{SIGNED[8]}({kind}({self.number_in(args[1], p[2])}))' if p[1][0] == 's' else f'{kind}({self.number_in(args[1], p[2])})'
            return out(0, f'{WORD[have]}({wide})')
        if head in ('ld', 'st'):
            return self.memory(op, p, args)
        if op in ('bar.sync', 'barrier.sync', 'bar.sync.aligned', 'barrier.sync.aligned') and len(args) in (1, 2):  # the block has 16, by their numbers
            return [f'::emu::named_barrier({self.bits(args[0], 4)});' if len(args) == 1 else f'::emu::named_barrier_count({self.bits(args[0], 4)}, {self.bits(args[1], 4)});']
        if op == 'nop' or head in ('prefetch', 'prefetchu') or (head == 'griddepcontrol'):
            return [';']
        if op in ('membar.warp', 'fence.proxy.async', 'fence.mbarrier_init.release.cluster'):
            return [';']
        if head in ('add', 'sub', 'mul', 'fma', 'mad', 'div', 'rcp', 'sqrt') and ty in ('f32', 'f64') and set(p[1:-1]) <= {'rn', 'ftz'} and (ty == 'f32' or 'ftz' not in p):
            return out(0, f'::emu::ptx_module::rounded<::emu::ptx::Arithmetic::{head}, {str("ftz" in p).lower()}>({", ".join(self.number_in(x, ty) for x in args[1:])})')
        if head in ('neg', 'abs') and ty in ('f32', 'f64') and len(p) == 2:
            return out(0, f'::emu::ptx_module::sign({self.bits(args[1], W)}, {str(head == "neg").lower()})')
        if op in ('neg.f16', 'abs.f16', 'neg.bf16', 'abs.bf16'):
            return out(0, f'::emu::ptx_module::sign_of_half<{"0x7C00" if ty == "f16" else "0x7F80"}>({self.bits(args[1], 2)}, {str(head == "neg").lower()})')
        if head == 'copysign' and ty in ('f32', 'f64') and len(p) == 2:
            sign = '0x80000000u' if W == 4 else '0x8000000000000000ull'
            return out(0, f'({self.bits(args[1], W)} & {sign}) | ({self.bits(args[2], W)} & ~{sign})')
        if head == 'slct' and len(p) == 3 and ty in ('s32', 'f32'):
            width = WIDTH[p[1]]
            return out(0, f'{self.number_in(args[3], ty)} >= 0 ? {self.bits(args[1], width)} : {self.bits(args[2], width)}')
        if op == 'cvt.sat.f32.f32':
            return out(0, f'::emu::bits<::uint32_t>(::__saturatef({self.number_in(args[1], ty)}))')
        if head == 'cvt' and len(p) == 4 and p[1] == 'rn' and p[2] in ('f32', 'f64') and ty in ('u8', 's8', 'u16', 's16'):
            return out(0, f'::emu::bits<{WORD[WIDTH[p[2]]]}>({"float" if p[2] == "f32" else "double"}({self.number_in(args[1], ty)}))')
        if head == 'cvt' and len(p) == 4 and p[1] == 'rzi' and p[2] in ('u8', 's8', 'u16', 's16') and ty in ('f32', 'f64'):
            kind = SIGNED[WIDTH[p[2]]] if p[2][0] == 's' else WORD[WIDTH[p[2]]]
            return out(0, f'{WORD[self.f.registers[args[0][0]]]}({SIGNED[8]}(::emu::ptx_module::whole<{kind}>({self.number_in(args[1], ty)})))')
        if op == 'cvt.rn.f16.f32':
            return out(0, f'::uint16_t(::emu::half_rn({self.number_in(args[1], ty)}))')
        if op == 'cvt.f32.f16':
            return out(0, f'::emu::bits<::uint32_t>(::emu::float_of_half({self.bits(args[1], 2)}))')
        if ty in ('f16', 'f16x2', 'bf16', 'bf16x2') and head in ('add', 'sub', 'mul', 'fma') and [x for x in p[1:-1] if x != 'rn'] == []:
            half, width = ('::__half' if ty[0] == 'f' else '::__nv_bfloat16'), 4 if ty.endswith('x2') else 2
            call = '::emu::ptx_module::halves_of' if width == 4 else '::emu::ptx_module::half_of'
            return out(0, f'{call}<{half}>(::__h{head}, {", ".join(self.bits(x, width) for x in args[1:])})')
        if (head in ('add', 'sub', 'addc', 'subc', 'mad', 'madc')) and ('cc' in p or head[-1] == 'c') and W in (4, 8):  # a carry goes from one instruction to the next
            word, wide = WORD[W], '::emu::ptx_module::Wide'
            a = [self.bits(x, W) for x in args[1:]]
            if head.startswith('mad'):
                need(p[1] in ('lo', 'hi'), op)
                n = [self.number_in(x, ty) for x in args[1:]]
                a = [f'{word}({a[0]} * {a[1]})' if p[1] == 'lo' else f'{word}(::emu::ptx_module::high({n[0]}, {n[1]}))', a[2]]
            minus = head.startswith('sub')
            carry = ('1 - carry' if minus else 'carry') if head[-1] == 'c' else '0'
            text = f'const {wide} sum = {wide}({a[0]}) {"-" if minus else "+"} {wide}({a[1]}) {"-" if minus else "+"} ({carry});'
            keep = f' carry = {"!" if minus else ""}bool(sum >> {8 * W} & 1);' if 'cc' in p else ''
            return [f'{{ {text}{keep} {self.target(args[0])} = {word}(sum); }}']
        if op == 'trap':
            return ['::emu::stop("trap");']
        return None

    def memory(self, op, p, args):
        """ld and st without an order: the lanes of a block run one after another between their meetings"""
        rest = p[1:]
        if 'local' in rest:  # no other thread sees it
            rest = [x for x in rest if x not in ('volatile', 'weak', 'relaxed')]
        if any(x in ('volatile', 'relaxed', 'acquire', 'release', 'mmio', 'seq_cst', 'weak', 'bulk') for x in rest):
            return None
        space = next((x.split('::')[0] for x in rest if x.split('::')[0] in SPACES), None)
        ty = rest[-1]
        width = WIDTH.get(ty)
        many = next((int(x[1:]) for x in rest if x in ('v2', 'v4', 'v8')), 1)
        known = {ty, 'v2', 'v4', 'v8', 'global', 'shared', 'shared::cta', 'shared::cluster', 'local', 'const', 'param', 'cached', 'uncached', 'invariant', 'nc', 'non_temporal'}
        if width is None or any(x not in known and not x.startswith('L') for x in rest):
            return None
        load = p[0] == 'ld'
        names, where = (args[0], args[1]) if load else (args[1], args[0])
        names = [x for x in split(names[1:-1])] if names[0] == '{' else [names]
        need(len(names) == many, op)
        at = self.place(where, space)
        lines = []
        for i, x in enumerate(names):
            spot = f'at + {i * width}'
            if load:
                if x == ['_']:
                    continue
                have = self.f.registers.get(x[0])
                need(have, f'{" ".join(x)} as a result')
                value = f'::emu::ptx_module::load<{SIGNED[width] if ty[0] == "s" else WORD[width]}>({spot})'
                lines.append(f'{name_of(x[0])} = {WORD[have]}({f"{SIGNED[8]}({value})" if ty[0] == "s" and have > width else value});')
            else:
                lines.append(f'::emu::ptx_module::store<{WORD[width]}>({spot}, {self.bits(x, width)});')
        return ['{ unsigned char* const at = ' + at + '; ' + ' '.join(lines) + ' }']

    def flow(self, op, words, body, at):
        head = op.split('.')[0]
        if head == 'bra':
            return [f'goto {name_of(words[0])};']
        if head == 'brx':
            index, table = split(words)
            targets = next((x[2] for x in body if x[0] == 'targets' and x[1] == table[0]), None)
            need(targets, f'{table[0]}: a table of branches that is not there')
            return [f'switch ({self.bits(index, 4)}) {{ ' + ' '.join(f'case {i}: goto {name_of(x)};' for i, x in enumerate(targets)) + ' default: ::emu::stop("brx.idx: an index outside of its table"); }']
        if op in ('ret', 'ret.uni'):
            return ['return;']
        if head == 'call':
            return self.call(words)
        return None

    def call(self, words):
        args = split(words)
        results = []
        if args[0][0] == '(':
            results = [x[0] for x in split(args.pop(0)[1:-1])]
        callee = args.pop(0)[0]
        params = [x[0] for x in split(args.pop(0)[1:-1])] if args and args[0][0] == '(' else []
        # A register as an argument has its bytes, as a .param has
        spot = lambda x: name_of(x) if x in self.f.variables else f'reinterpret_cast<unsigned char*>(&{name_of(x)})'
        for x in results + params:
            need(x in self.f.variables or self.register(x) is not None or x == '_', f'{x}: an argument that is not known')
        given = ', '.join(spot(x) for x in params) or 'nullptr'
        result = spot(results[0]) if results and results[0] != '_' else 'nullptr'
        if self.register(callee) is not None:
            # Never the register as a host address: it has to be one of the functions of the module that this call may reach
            # (GB10 gpuq 2675: another address, or a function that .calltargets does not list, ends the kernel with 700).
            need(len(args) == 1, f'call through {callee}: an indirect call needs a .callprototype or .calltargets label')
            label = args.pop(0)[0]
            lists = {x[1]: x[2] for x in self.f.body if x[0] == 'targets'}
            if label in lists:
                allowed = lists[label]
                for x in allowed:
                    need(x in self.m.functions, f'{x}: a function of .calltargets that is not there')
                sizes = None
            else:
                need(label in self.f.prototypes, f'{label}: no .callprototype or .calltargets of this name')
                allowed, sizes = [x for x, g in self.m.functions.items() if g.defined], self.f.prototypes[label]
            value, cases = name_of(callee), []
            for x in allowed:
                g = self.m.functions[x]
                need(g.defined, f'{x}: an indirect call to a function outside of the module')
                self.f.calls.add(x)
                mine = ([r.size for r in g.results], [q.size for q in g.params])
                if sizes is not None and mine != sizes:
                    cases.append(f'if ({value} == ::uint64_t(::uintptr_t(&{name_of(x)}))) ::emu::stop("call through {label}: {x} has other sizes of results or parameters than the .callprototype, which PTX leaves undefined");')
                else:
                    cases.append(f'if ({value} == ::uint64_t(::uintptr_t(&{name_of(x)}))) {{ {name_of(x)}({result}, given); break; }}')
            cases.append(f'::emu::stop("call through {callee}: not a function of the module that the call may reach (a GB10 ends the kernel with error 700, CUDA_ERROR_ILLEGAL_ADDRESS)");')
            return [f'{{ unsigned char* given[] = {{{given}}}; do {{ ' + ' '.join(cases) + ' } while (false); }']
        else:
            need(callee in self.m.functions, f'{callee}: a function that is not there')
            f = self.m.functions[callee]
            if f.defined:
                self.f.calls.add(callee)
                target = name_of(callee)
            else:
                need(callee in SYSTEM, f'{callee}: a function outside of the module')
                target = f'::emu::ptx_module::system_{callee.strip("_").removesuffix("_ptsz")}'
        return [f'{{ unsigned char* given[] = {{{given}}}; {target}({result}, given); }}']

    # -- one statement for inline_ptx.py ---------------------------------------------------------------------------------------------------------------
    def through(self, op, words):
        """The instruction as one asm statement. Its registers are variables in it, and so are the addresses, with what is added to them. A number stays one if inline_ptx.py takes it so, and is a
        variable otherwise"""
        p = op.split('.')
        if p[-1] in ('f32', 'f64', 'f16', 'f16x2', 'bf16', 'bf16x2') and p[0] in ('add', 'sub', 'mul') and not {'rn', 'rz', 'rm', 'rp'} & set(p):
            p.insert(1, 'rn')
        order = {'relaxed', 'acquire', 'release', 'acq_rel', 'seq_cst', 'volatile', 'mmio'} & set(p)
        if p[0] in ('atom', 'red') and not {'async'} & set(p) and not order:
            p.insert(1, 'relaxed')
            if not {'cta', 'cluster', 'gpu', 'sys'} & set(p):
                p.insert(2, 'gpu')
            order = {'relaxed'}
        # An address of global memory is a generic one, and one of shared memory becomes it, as the forms with an order are there for these
        generic = p[0] in ('atom', 'red', 'ld', 'st') and order and 'async' not in p
        shared = any(x.startswith('shared') for x in p)
        if generic:
            p = [x for x in p if x.split('::')[0] not in ('global', 'shared', 'cached', 'uncached')]
        op = '.'.join(p)
        operands, extra = [], {}

        def name(expression, width):
            extra[f'%x{len(extra)}'] = expression, width
            return f'%x{len(extra) - 1}'
        for o in split(words):
            out, k = [], 0
            while k < len(o):
                if o[k] == '[' and ']' in o[k:]:
                    end = o.index(']', k)
                    inner = o[k + 1:end]
                    if ',' not in inner:
                        t = inner[0]
                        narrow = (self.register(t) is not None and self.f.registers[t] == 4) or (self.register(t) is None and shared)
                        place = self.place(o[k:end + 1], 'shared' if shared else 'local' if 'local' in p else 'global')
                        if generic:
                            out += ['[', name(f'::uint64_t(::uintptr_t({place}))', 8), ']']
                        else:
                            out += ['[', name(self.value(inner, 4 if narrow else 8), 4 if narrow else 8) if len(inner) > 1 or self.register(t) is None else t, ']']
                        k = end + 1
                        continue
                out.append(o[k])
                k += 1
            operands.append(out)
        found = None
        for numbers in (False, True):
            if numbers:
                again = []
                for n, o in enumerate(operands):
                    joined = o[1:] if o[:1] == ['-'] and len(o) == 2 else o
                    v = self.number(joined[0]) if len(joined) == 1 else None
                    if v:
                        width = v[1] or (8 if p[-1].endswith('64') else 2 if p[-1].endswith('16') and p[0] not in ('prmt',) else 4)
                        again.append([name(self.value(o, width), width)])
                    else:
                        again.append(o)
                if again == operands:
                    break
                operands = again
            width = lambda t: extra[t][1] if t in extra else self.f.registers[t]
            tokens = [w for o in operands for w in o]
            registers = [w for w in dict.fromkeys(tokens) if w in extra or self.register(w) is not None]
            shape = (op, ' , '.join(' '.join(f'R{registers.index(w)}:{width(w)}' if w in registers else w for w in o) for o in operands))
            found = Writer.trials.get(shape)
            if found is None:
                found = Writer.trials[shape] = self.choose(op, operands, registers, [width(r) for r in registers], set(extra))
            if not isinstance(found, str):
                break
        if isinstance(found, str):
            raise Refuse(found)
        template, kinds, written = found
        before, outs, ins, after = [], [], [], []
        for i, r in enumerate(registers):
            kind = kinds[i]
            value = extra[r][0] if r in extra else name_of(r)
            word = WORD.get(width(r))
            if kind in 'fd':
                plain = 'float' if kind == 'f' else 'double'
                before.append(f'{plain} v{i} = ::emu::bits<{plain}>({value});')
                if i in written:
                    after.append(f'{value} = ::emu::bits<{word}>(v{i});')
            else:
                before.append(f'{WORD[{"r": 4, "l": 8, "h": 2, "b": 1, "p": 4, "q": 16}[kind]]} v{i} = {value};')
                if i in written:
                    after.append(f'{value} = {word}(v{i});')
        # The numbers of the operands are their order in the statement: what it writes, and then the rest
        for i in written:
            outs.append(f'"+{"r" if kinds[i] == "p" else kinds[i]}"(v{i})')
        for i in range(len(registers)):
            if i not in written:
                ins.append(f'"{"r" if kinds[i] == "p" else kinds[i]}"(v{i})')
        statement = f'{inline_ptx.MARKER} volatile({json.dumps(template)} : {", ".join(outs)} : {", ".join(ins)} : "memory");'
        return ['{ ' + ' '.join(before) + ' ' + statement + ' ' + ' '.join(after) + ' }']

    def choose(self, op, operands, registers, widths, fixed):
        """The constraints under which inline_ptx.py takes the instruction, by asking it"""
        options = [KINDS.get(w, '') if w else 'p' for w in widths]
        if '' in options:
            return f'{op}: a register that no statement takes'
        first = [i for i, r in enumerate(registers) if operands and r in operands[0] and r not in fixed]
        message, places = None, [i for i, o in enumerate(options) if len(o) > 1]
        for written in ([first, []] if first else [[]]):
            for flip in range(1 << min(6, len(places))):
                kinds = [o[flip >> places.index(i) & 1] if i in places[:6] else o[0] for i, o in enumerate(options)]
                order = written + [i for i in range(len(registers)) if i not in written]
                slot = {registers[i]: k for k, i in enumerate(order)}
                text, head, tail = [], [], []
                for i, r in enumerate(registers):
                    if not widths[i]:
                        head.append(f'.reg .pred q{slot[r]};' + ('' if i in written else f' setp.ne.u32 q{slot[r]}, %{slot[r]}, 0;'))
                        if i in written:
                            tail.append(f'selp.u32 %{slot[r]}, 1, 0, q{slot[r]};')
                predicate = {r for i, r in enumerate(registers) if not widths[i]}
                for o in operands:
                    words = [(f'q{slot[w]}' if w in predicate else f'%{slot[w]}') if w in slot else ('%%' + w[1:] if w.startswith('%') else w) for w in o]
                    text.append(''.join(words) if not any(w in '{}' for w in words) else ' '.join(words).replace(' ,', ','))
                template = ('{ ' + ' '.join(head) + ' ' if head else '') + f'{op}{" " if text else ""}{", ".join(text)};' + (' ' + ' '.join(tail) + ' }' if head else '')
                constraint = lambda i: 'r' if kinds[i] == 'p' else kinds[i]
                source = (f'{inline_ptx.START}\n{inline_ptx.MARKER} volatile({json.dumps(template)} : ' + ', '.join(f'"+{constraint(i)}"(v{i})' for i in written) + ' : ' +
                          ', '.join(f'"{constraint(i)}"(v{i})' for i in order[len(written):]) + ' : "memory");')
                try:
                    inline_ptx.translate(source, strict=True)
                    return template, kinds, written
                except inline_ptx.Refuse as error:
                    message = message or str(error)
        return message or op

    def write(self):
        f = self.f
        out = [f'static void {name_of(f.name)}(unsigned char* result, unsigned char* const* parameter) {{', '  (void)result, (void)parameter;', '  bool carry = false; (void)carry;']
        by = collections.defaultdict(list)
        for name, width in f.registers.items():
            by[width].append(name_of(name))
        body = []
        for item in f.body:
            if item[0] == 'label':
                body.append(f'{name_of(item[1])}:;')
            elif item[0] == 'do':
                _, guard, op, words = item
                try:
                    lines = self.flow(op, words, f.body, item) or self.plain(op, split(words)) or self.through(op, words)
                    self.report[op] += 1
                except Refuse as error:
                    self.refused[op] += 1
                    self.reasons.setdefault(op, f'{" ".join([op, *words])}: {error}')
                    lines = [f'::emu::stop({json.dumps(f"PTX that is not there: {error}")});']
                text = ' '.join(lines)
                if guard:
                    text = f'if ({"!" if guard[0] == "!" else ""}{name_of(guard.lstrip("!"))}) {{ {text} }}'
                body.append(text)
        used = set(re.findall(r'\bp_\w+', '\n'.join(body)))
        for width, names in sorted(by.items()):
            names = [n for n in names if n in used]
            for i in range(0, len(names), 12):
                out.append(f'  {WORD[width]} {", ".join(n + "{}" for n in names[i:i + 12])};')
        for v in f.variables.values():
            if v.space in ('local', 'param'):
                out.append(f'  alignas({max(v.align, 1)}) unsigned char {name_of(v.name)}[{max(v.size, 1)}]{" = {}" if v.space == "param" else ""}; (void){name_of(v.name)};')
        return out + ['  ' + line for line in body] + ['}']


PROLOGUE = """// Made by tools/ptx_module.py
#include "ptx_module.h"
"""


def translate(text, strict=False):
    module = Module(text)
    layout = {}

    def offsets(symbol):
        return f'offset_{name_of(symbol)}'
    code, report, refused, reasons, fused, carried = [], collections.Counter(), collections.Counter(), {}, 0, 0
    for f in module.functions.values():
        if not f.defined:
            continue
        n, m = fuse(f)
        fused, carried = fused + n, carried + m
        w = Writer(module, f, offsets)
        code += w.write() + ['']
        report += w.report
        refused += w.refused
        reasons.update(w.reasons)
    if strict and refused:
        raise Refuse('not there: ' + ', '.join(f'{op} ({n})' for op, n in refused.most_common(12)))
    out = [PROLOGUE, 'namespace {', '']
    for f in module.functions.values():
        if f.defined:
            out.append(f'void {name_of(f.name)}(unsigned char* result, unsigned char* const* parameter);')
    # Shared variables: each has its place in the block of the kernels that come to it. The dynamic ones lie behind all of them.
    everything = {**module.variables, **{v.name: v for f in module.functions.values() for v in f.variables.values()}}

    def names_in(v):
        """The places in the initial value of a variable that have the address of a function or a variable"""
        for i, x in enumerate(v.values or []):
            m = re.fullmatch(r'(?:generic\()?([A-Za-z_$][\w$]*)\)?(?:\+(\d+))?', x)
            if m:
                need(v.unit == 8 and (m[1] in module.functions or m[1] in everything and everything[m[1]].space in ('global', 'const')), f'{x} as an initial value of {v.name}')
                yield i, m[1], int(m[2] or 0)

    def reached(start):
        """The shared variables that a kernel comes to, also by functions whose addresses it can have"""
        seen, todo = set(), [start.name]
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            if x in module.functions:
                todo += [*module.functions[x].calls, *module.functions[x].uses]
            elif x in everything:
                todo += [name for _, name, _ in names_in(everything[x])]
        return {x for x in seen if x in everything and everything[x].space == 'shared'}
    shared = [v for v in everything.values() if v.space == 'shared']
    kernels = {f.name: reached(f) for f in module.functions.values() if f.entry and f.defined}
    for v in shared:
        if v.size:  # the first place where no variable is that a kernel has together with this one
            others = sorted((layout[x], layout[x] + everything[x].size) for x in set().union(*(k for k in kernels.values() if v.name in k)) if x in layout)
            spot = 0
            for begin, end in others:
                if spot + v.size <= begin:
                    break
                spot = max(spot, (end + v.align - 1) // v.align * v.align)
            layout[v.name] = spot
    ends = {k: max([layout[x] + everything[x].size for x in names if x in layout] or [0]) for k, names in kernels.items()}
    for v in shared:
        if not v.size:  # behind the others in each kernel that has it
            layout[v.name] = -(-max([ends[k] for k, names in kernels.items() if v.name in names] or [0]) // 16 * 16)
    for v in shared:
        out.append(f'[[maybe_unused]] constexpr ::uint32_t offset_{name_of(v.name)} = {layout[v.name]};')
    globals_ = [v for v in everything.values() if v.space in ('global', 'const')]
    for v in globals_:
        out.append(f'[[maybe_unused]] unsigned char* {name_of(v.name)};')
    body = '\n'.join(code)
    source = '\n'.join(out) + '\n\n' + inline_ptx.START + '\n' + body.replace('static void', 'void')
    lowered, _ = inline_ptx.translate(source, strict=False) if inline_ptx.MARKER in source else (source.replace(inline_ptx.START, ''), None)
    tail = ['']
    tail.append('const ::emu::ptx_module::Global globals_[] = {')
    for v in globals_:
        tail.append(f'  {{{json.dumps(v.original)}, &{name_of(v.name)}}},')
    tail += ['  {nullptr, nullptr}};']
    start, layouts = len(tail), []
    tail.append('const ::emu::ptx_module::Kernel kernels_[] = {')
    for f in module.functions.values():
        if f.entry and f.defined:
            dynamic = max([layout[x] for x in kernels[f.name] if not everything[x].size] or [ends[f.name]])
            at, places = 0, []
            for x in f.params:
                at = -(-at // x.align) * x.align
                places.append(at)
                at += x.size
            cluster = f.limits.get('reqnctapercluster', ['0', '0'])
            cluster = cluster + ['1' if cluster[0] != '0' else '0'] * (3 - len(cluster))
            layouts.append(f'const ::uint32_t places_{len(layouts)}[] = {{{"".join(f"{x}, " for x in places)}~0u}};')
            tail.append(f'  {{{json.dumps(f.name)}, {name_of(f.name)}, {ends[f.name]}, {dynamic}, {at}, places_{len(layouts) - 1}, {{{", ".join(cluster)}}}}},')
    seed = 1469598103934665603
    for b in text.encode(errors='surrogateescape'):
        seed = (seed ^ b) * 1099511628211 & (1 << 64) - 1
    tail[start:start] = layouts
    tail += ['  {nullptr, nullptr, 0, 0, 0, nullptr}};', 'void names_() {']
    for v in globals_:
        for i, name, more in names_in(v):
            tail.append(f'  ::emu::ptx_module::initial({name_of(v.name)} + {8 * i}, ::uint64_t(::uintptr_t({"&" if name in module.functions else ""}{name_of(name)})) + {more});')
    tail += ['}', f'const ::emu::ptx_module::Image image_{{{seed}ull, kernels_, globals_, names_}};', 'const ::emu::ptx_module::Added added_(&image_);', '}  // namespace', '']
    return lowered + '\n' + '\n'.join(tail), {'lowered': dict(report), 'refused': dict(refused), 'reasons': reasons, 'fused': fused, 'carried': carried}


FLAGS = ['-std=c++17', '-O1', '-w', '-pthread', '-fPIC', '-shared', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_ENABLE_TEXTURES',
         '-DCUDA_EMU_ENABLE_HALF_CLASSES']


# What every device has. Those with a stream have a second name for programs whose default stream is that of the host's thread
STREAMS = ('MemcpyAsync', 'Memcpy2DAsync', 'Memcpy3DAsync', 'MemsetAsync', 'Memset2DAsync', 'Memset3DAsync', 'StreamWaitEvent', 'EventRecord', 'LaunchDeviceV2')
SYSTEM = {'vprintf', '__assertfail', 'malloc', 'free', 'cudaGraphSetConditional', 'cudaGraphLaunch', 'cudaGraphKernelNodeUpdatesApply', 'cudaGraphKernelNodeSetParam', 'cudaGraphKernelNodeSetEnabled',
          'cudaGraphKernelNodeSetGridDim'} | {'__cudaCDP2' + x for x in STREAMS} | {f'__cudaCDP2{x}_ptsz' for x in STREAMS} | {'__cudaCDP2' + x for x in (
              'GetParameterBufferV2', 'StreamCreateWithFlags', 'StreamDestroy', 'EventCreateWithFlags', 'EventDestroy', 'GetLastError', 'PeekAtLastError', 'GetErrorString', 'GetErrorName',
              'GetDevice', 'GetDeviceCount', 'RuntimeGetVersion', 'DeviceGetAttribute', 'DeviceGetLimit', 'DeviceGetCacheConfig', 'DeviceGetSharedMemConfig', 'Malloc', 'Free',
              'FuncGetAttributes', 'OccupancyMaxActiveBlocksPerMultiprocessor', 'OccupancyMaxActiveBlocksPerMultiprocessorWithFlags')}


def statements(text):
    """The declarations and functions of a module: (linkage, kind, name, words)"""
    text = re.sub(r'(?m)^\s*(?:\.(?:loc|file)\b|#)[^\n]*', '', re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)))
    words, depth, one = TOKEN.findall(text), 0, []
    i = 0
    while i < len(words):
        t = words[i]
        i += 1
        if not one and t in ('.version', '.target', '.address_size'):
            i += 1
            while i < len(words) and words[i] == ',':
                i += 2
            continue
        one.append(t)
        depth += (t == '{') - (t == '}')
        if depth or not (t == ';' or t == '}' and {'.func', '.entry', '.section'} & set(one[:4])):
            continue
        if one != [';'] and one[0] != '.section':
            kind = next((x for x in one[:4] if x in ('.func', '.entry', '.global', '.const', '.shared')), None)
            need(kind, f'{" ".join(one[:4])} between modules')
            at = one.index(kind) + 1
            if kind in ('.func', '.entry'):
                if one[at] == '(':
                    at = one.index(')', at) + 1
            else:
                while one[at].startswith('.') or one[at - 1] == '.align':
                    at = one.index(')', at) + 1 if one[at] == '.attribute' else at + 1
            linkage = next((x for x in one[:at] if x in ('.visible', '.extern', '.weak', '.common')), None)
            yield '.extern' if t == ';' and kind == '.func' and linkage != '.weak' else linkage, kind, one[at], one
        one = []


def compact(words):
    out = ''
    for w in words:
        out += (' ' if out and re.match(r'[\w$%.]', w) and re.match(r'[\w$%.]', out[-1]) else '') + w
    return out


def join(texts):
    """One module of several, as nvlink makes one program of the device code of several sources. A name that is only its source's own gets a number if another source has it too"""
    parts = [list(statements(x)) for x in texts]
    where = collections.defaultdict(set)
    for i, part in enumerate(parts):
        for _, _, name, _ in part:
            where[name].add(i)
    out, have, wanted = [re.match(r'(?s).*?\.address_size\s+64', texts[0])[0]], {}, {}
    for i, part in enumerate(parts):
        mine = {name: f'{name}__of_{i}' for linkage, _, name, words in part if linkage is None and len(where[name]) > 1}
        for linkage, kind, name, words in part:
            words = [mine.get(x, x) for x in words]
            name = mine.get(name, name)
            if linkage == '.extern':
                wanted.setdefault(name, words)
            elif name in have:
                need(linkage in ('.weak', '.common') or have[name] in ('.weak', '.common') or words[-1] == ';' and kind == '.func' or linkage is None, f'{name}: two sources define it')
            elif not (words[-1] == ';' and kind == '.func'):
                have[name] = linkage
                out.append(compact(words))
            else:
                wanted.setdefault(name, words)
    memory = {name for name, words in wanted.items() if '.shared' in words[:3] and words[-3:] == ['[', ']', ';']}  # what a launch adds
    first = [compact(words) for name, words in wanted.items() if name in SYSTEM | memory]
    lacking = [name for name in wanted if name not in have and name not in SYSTEM | memory]
    need(not lacking, f'no source defines {", ".join(lacking[:5])}')
    return '\n'.join([out[0], *first, *out[1:]]) + '\n'


def compile_library(text, to):
    root = pathlib.Path(__file__).resolve().parent.parent
    headers = next(p for p in (root / 'emu', root / 'include/cuda_emulator', root) if (p / 'nvcc.h').exists())
    source = to.with_suffix('.cpp')
    source.write_text(text, errors='surrogateescape')
    try:
        subprocess.run([os.environ.get('CXX', 'g++'), *FLAGS, f'-I{headers}', f'-I{headers / "include"}', source, '-o', to], check=True)
    except subprocess.CalledProcessError as error:
        raise Refuse('the C++ of the module does not compile') from error
    finally:
        source.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source', type=pathlib.Path)
    parser.add_argument('-o', '--output', type=pathlib.Path)
    parser.add_argument('--library', type=pathlib.Path, help='compile it, too, to a library that a running program loads')
    parser.add_argument('--strict', action='store_true', help='refuse a module with an instruction that is not there')
    parser.add_argument('--report', type=pathlib.Path)
    options = parser.parse_args()
    try:
        if not options.output and not options.library:
            parser.error('-o or --library')
        text, report = translate(options.source.read_text(errors='surrogateescape'), options.strict)
        if options.output:
            options.output.write_text(text, errors='surrogateescape')
        if options.library:
            compile_library(text, options.library)
        if options.report:
            options.report.write_text(json.dumps(report, indent=1))
    except (OSError, Refuse, inline_ptx.Refuse) as error:
        sys.exit(f'ptx_module.py: {options.source}: {error}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gives `kernel<<<grid, block, bytes, stream>>>(arguments)` to a C++ compiler that has no such syntax. docs/LAUNCH_SYNTAX.md says how it is used.

    g++ ... -include nvcc.h -include launch_syntax.h -x c++ -E program.cu -o program.ii
    launch_syntax.py program.ii -o lowered.ii

It works on the tokens of the preprocessed source and replaces the launch where it stands, so it takes every place that an expression has. What the kernel is, a template, an overload or a
pointer, is left to the compiler: the name goes into two lambdas of emu/launch_syntax.h."""
import argparse
import pathlib
import re
import sys

TOKEN = re.compile(
    r'(?:u8|[uUL])?R"(?P<tag>[^ ()\\\t\r\n]{0,16})\(.*?\)(?P=tag)"'
    r'|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\''
    r'|^[ \t]*#[^\n]*'
    r'|[a-zA-Z_$][\w$]*|\.?\d(?:[eEpP][+-]|\'?[\w.])*|::|->|<<<|>>>|<<|>>|\s+|.', re.S | re.M)
NAME = re.compile(r'[a-zA-Z_$][\w$]*\Z')
OPEN, CLOSE = {'(': ')', '[': ']', '{': '}'}, {')': '(', ']': '[', '}': '{'}
# In front of a name these end it, although they look like one
WORDS = {'return', 'else', 'do', 'case', 'throw', 'co_return', 'co_await', 'co_yield', 'and', 'or', 'not', 'if', 'while', 'for', 'switch', 'new', 'delete', 'goto', 'constexpr', 'operator', 'sizeof'}
TRAPS = 'cuda_emu_ptx_translation_required'  # what ptx_traps.h leaves for inline_ptx.py, in front of the source
MARK, KERNEL = 'cuda_emu_launch_syntax_here', 'cuda_emu_kernel_here'
TYPES = {'int', 'char', 'short', 'long', 'float', 'double', 'bool', 'unsigned', 'signed', 'const', 'volatile', 'auto'}


class Refuse(ValueError):
    pass


class Unit:
    def __init__(self, text):
        self.tokens = [m[0] for m in TOKEN.finditer(text)]

    def blank(self, i):
        t = self.tokens[i]
        return t == '' or t.isspace() or t.lstrip()[:1] == '#'

    def before(self, i):
        i -= 1
        while i >= 0 and self.blank(i):
            i -= 1
        return i

    def behind(self, i):
        i += 1
        while i < len(self.tokens) and self.blank(i):
            i += 1
        return i

    def at(self, i):
        return self.tokens[i] if 0 <= i < len(self.tokens) else ''

    def line(self, i):
        """What the compiler would name as the place"""
        line, file = 1, 'the source'
        for t in self.tokens[:i]:
            m = re.match(r'\s*#(?:line)?\s*(\d+)(?:\s+"((?:[^"\\]|\\.)*)")?', t)
            if m:
                line, file = int(m[1]) - 1, m[2] or file
            line += t.count('\n')
        return f'{file}:{line}'

    def opening(self, i):
        """The bracket that the one at i closes"""
        stack = []
        while i >= 0:
            t = self.tokens[i]
            if t in CLOSE:
                stack.append(CLOSE[t])
            elif t in OPEN:
                if stack.pop() != t:
                    raise Refuse('brackets that do not match')
                if not stack:
                    return i
            i -= 1
        raise Refuse('a bracket without its other one')

    def closing(self, i):
        stack = []
        while i < len(self.tokens):
            t = self.tokens[i]
            if t in OPEN:
                stack.append(OPEN[t])
            elif t in CLOSE:
                if stack.pop() != t:
                    raise Refuse('brackets that do not match')
                if not stack:
                    return i
            i += 1
        raise Refuse('a bracket without its other one')

    def arguments(self, i):
        """The < of the template arguments that end with the token at i"""
        depth = 0
        while i >= 0:
            t = self.tokens[i]
            if t in ('>', '>>', '>>>'):
                depth += len(t)
            elif t == '<':
                depth -= 1
                if not depth:
                    return i
            elif t in CLOSE:
                i = self.opening(i)
            elif t in (';', '{', '('):
                break
            i -= 1
        raise Refuse('template arguments without a beginning')

    def callee(self, end):
        """The first token of the name or expression whose last token is at end"""
        i = end
        while True:
            t = self.at(i)
            if t in ('>', '>>', '>>>'):  # name<...>
                i = self.before(self.arguments(i))
                if not NAME.match(self.at(i)) or self.at(i) in WORDS:
                    raise Refuse('template arguments without a name')
            elif t in (')', ']'):  # (*pointer), table[i], object.get()
                i = self.opening(i)
                j = self.before(i)
                if t == ']' or (NAME.match(self.at(j)) and self.at(j) not in WORDS) or self.at(j) in (')', ']', '>', '>>', '>>>'):
                    if self.at(j) in ('>', '>>', '>>>') and t == ')' and not self.call(j):
                        return i
                    i = j
                    continue
            elif not NAME.match(t) or t in WORDS:
                raise Refuse('no kernel in front of <<<')
            j = self.before(i)
            if self.at(j) == 'template':
                i, j = j, self.before(j)
            if self.at(j) == '::':
                k = self.before(j)
                if (NAME.match(self.at(k)) and self.at(k) not in WORDS) or self.at(k) in ('>', '>>', '>>>'):
                    i = k
                    continue
                i = j
                if self.at(self.before(i)) not in ('.', '->'):
                    return i
                j = self.before(i)
            if self.at(j) in ('.', '->'):
                i = self.before(j)
                continue
            if self.at(j) == 'typename':
                i = j
            return i

    def call(self, i):
        try:
            return NAME.match(self.at(self.before(self.arguments(i))))
        except Refuse:
            return False

    def named(self, i, end):
        """The last name in the tokens from i to end, before a default or the size of an array. None if there is none that a program could use"""
        last, depth = None, 0
        for j in range(i, end):
            t = self.tokens[j]
            if t in ('=', '[') and not depth:
                break
            if t in ('(', '{'):
                return None
            depth += (t == '<') - (len(t) if t in ('>', '>>', '>>>') else 0)
            if not self.blank(j):
                last = t
        return last if last and NAME.match(last) and last not in TYPES else None

    def parts(self, i, end):
        """The ranges between the commas of a list"""
        depth, start, out = 0, i, []
        for j in range(i, end):
            t = self.tokens[j]
            depth += (t in OPEN) - (t in CLOSE) + (t == '<') - (len(t) if t in ('>', '>>', '>>>') else 0)
            if t == ',' and not depth:
                out.append((start, j))
                start = j + 1
        return [*out, (start, end)] if any(not self.blank(j) for j in range(i, end)) else []

    def kernel(self, i):
        """What to put into the kernel whose mark is at i, and where: a place in kernel_types.h. Nothing for a declaration, or if a parameter has no name"""
        at = self.behind(i)
        while True:
            t = self.at(at)
            if t in ('', ';', '{', '='):
                return None
            if t == '[':
                at = self.behind(self.closing(at))
            elif t == '(':
                name = self.before(at)
                if self.at(name) not in ('__attribute__', 'alignas', 'decltype', '__declspec'):
                    break
                at = self.behind(self.closing(at))
            else:
                at = self.behind(at)
        first = self.before(self.arguments(name)) if self.at(name) in ('>', '>>', '>>>') else name
        if not NAME.match(self.at(first)) or self.at(first) in WORDS:
            return None
        end = self.closing(at)
        body = self.behind(end)
        while self.at(body) not in ('{', ';', '', '='):
            body = self.behind(self.closing(body) if self.at(body) in OPEN else body)
        if self.at(body) != '{':
            return None
        types = []
        for a, b in self.parts(at + 1, end):
            text = ''.join(self.tokens[a:b]).strip()
            if text == 'void':
                continue
            p = self.named(a, b)
            before = [t for t in self.tokens[a:b][:self.tokens[a:b].index(p)] if t.strip() and t not in ('const', 'volatile', 'struct', 'enum', 'typename', '::')] if p else []
            if not before:  # a type without a name
                return None
            types.append(f'decltype({p})' + ('...' if '...' in text else ''))
        callee = ''.join(self.tokens[first:name + 1])
        j = self.before(i)
        while self.at(j) in ('static', 'inline', 'extern', 'void', 'constexpr') or self.at(j)[:1] == '"' or self.at(j) in (')', ']'):
            j = self.before(self.opening(j) if self.at(j) in CLOSE else j)
            if self.at(j) in ('__attribute__', '__declspec'):
                j = self.before(j)
        if self.at(j) == '>' and first == name:
            left = self.arguments(j)
            if self.at(self.before(left)) != 'template':
                return None
            given = []
            for a, b in self.parts(left + 1, j):
                p = self.named(a, b)
                if not p or p in ('class', 'typename', 'auto'):
                    return None
                given.append(p + ('...' if '...' in ''.join(self.tokens[a:b]).split('=')[0] else ''))
            callee += f'<{", ".join(given)}>'
        elif self.at(j) not in ('', ';', '{', '}', '>', TRAPS):
            return None
        return body, (f' ::emu::kernels::known<{", ".join(types)}>([](auto cuda_emu_x) -> decltype(static_cast<decltype(cuda_emu_x)>(&{callee})) {{ '
                      f'return static_cast<decltype(cuda_emu_x)>(&{callee}); }});')

    def kernels(self):
        for i in range(len(self.tokens) - 1, -1, -1):
            if self.tokens[i] == KERNEL:
                self.tokens[i] = ''
                try:
                    found = self.kernel(i)
                except Refuse:
                    found = None  # an odd declaration is for the compiler to judge
                if found:
                    self.tokens[found[0]] += found[1]

    def lower(self):
        """Replaces the launches from the last to the first, as one can be in the arguments of another"""
        count = 0
        for i in range(len(self.tokens) - 1, -1, -1):
            if self.tokens[i] != '<<<':
                continue
            try:
                j = self.behind(i)
                while self.at(j) != '>>>' or self.at(self.behind(j)) != '(':
                    if j >= len(self.tokens) or self.at(j) in (';', *CLOSE):
                        raise Refuse('<<< without >>>( behind it')
                    j = self.behind(self.closing(j) if self.at(j) in OPEN else j)
                left = self.behind(j)
                right = self.closing(left)
                start = self.callee(self.before(i))
            except Refuse as error:
                raise Refuse(f'{self.line(i)}: {error}') from None
            text = lambda a, b: ''.join(self.tokens[a:b])
            kernel, how, given = text(start, i).strip(), text(i + 1, j).strip(), text(left + 1, right)
            if not how:
                raise Refuse(f'{self.line(i)}: a launch without a grid')
            self.tokens[start:right + 1] = [
                f'::emu::syntax::bind(::emu::syntax::Config({how}), [=](auto cuda_emu_x) -> decltype(::emu::syntax::parameters({kernel}, cuda_emu_x)) {{ return {{}}; }}, '
                f'[=](auto cuda_emu_x) -> decltype(static_cast<decltype(cuda_emu_x)>({kernel})) {{ return static_cast<decltype(cuda_emu_x)>({kernel}); }}, '
                f'[=](auto&&... cuda_emu_p) {{ {kernel}(static_cast<decltype(cuda_emu_p)&&>(cuda_emu_p)...); }})({given})']
            count += 1
        return count


def lower(text):
    if '<<<' not in text and KERNEL not in text:
        return text, 0
    unit = Unit(text)
    unit.kernels()
    count = unit.lower()
    if count and MARK not in text:
        raise Refuse('launch_syntax.h is not in the source: g++ -include nvcc.h -include launch_syntax.h')
    return ''.join(unit.tokens), count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source', type=pathlib.Path)
    parser.add_argument('-o', '--output', type=pathlib.Path, required=True)
    options = parser.parse_args()
    try:
        text, count = lower(options.source.read_text(errors='surrogateescape'))
        options.output.write_text(text, errors='surrogateescape')
    except (OSError, Refuse) as error:
        sys.exit(f'launch_syntax.py: {error}')
    print(f'{count} launches')


if __name__ == '__main__':
    main()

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
MARK = 'cuda_emu_launch_syntax_here'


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
                f'[=](auto&&... cuda_emu_p) {{ {kernel}(static_cast<decltype(cuda_emu_p)&&>(cuda_emu_p)...); }})({given})']
            count += 1
        return count


def lower(text):
    if '<<<' not in text:
        return text, 0
    unit = Unit(text)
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

# SPDX-License-Identifier: Apache-2.0
def expected(index, forms, mutant):
    base = 1 << 32
    a = base - 1 if index & 1 else index * 0x9e3779b9 % base
    b = 0 if mutant or index & 2 else index * 0x85ebca6b % base
    return a + b, int(a < b) * (base - 1) * base + (a - b) % base

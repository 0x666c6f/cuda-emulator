# SPDX-License-Identifier: Apache-2.0
MODULUS = 1 << 32
EDGE = (0, 1, 2, 0x7fffffff, 0x80000000, 0x80000001,
        0xfffffffd, 0xfffffffe, 0xffffffff)


def expected(index, forms, mutant):
    a = EDGE[index // 9] if index < 81 else index * 0x9e3779b9 % MODULUS
    b = EDGE[index % 9] if index < 81 else index * 0x85ebca6b % MODULUS
    total = a + b
    wrapped = total % MODULUS
    return wrapped if mutant else min(total, MODULUS - 1), wrapped

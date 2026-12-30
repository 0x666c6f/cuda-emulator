# Release and acquire under the race check

[check.cpp](check.cpp) has 44 small kernels with the compiler's own atomics, as libcu++ uses them. In each a lane writes data and tells of it, and another one reads it. By the rules of C++ 22 of them are in order and must end, and 22 are not and must stop with a data race.

- **Covered:** all orders of loads, stores, updates and swaps, words of 8 to 64 bits, updates and stores between the two, a third lane that hands on, C++ fences, both kinds of fence mixed with release and acquire, shared memory, and two blocks.
- **`check.py --faults`** puts 13 faults into the race check, such as a release that a later store does not end. Some case must notice each.

This is the emulator's reading of the C++ rules. It says nothing of the order or time of a device. [libcu_wait](../libcu_wait/README.md) has the same with the classes of libcu++.

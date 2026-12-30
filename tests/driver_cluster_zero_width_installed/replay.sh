#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
prefix=$1
libdir=$2
work=$3
archive="$prefix/$libdir/libcuda_emulator_sim.a"
for mode in legacy per-thread; do
    flags=()
    if [[ "$mode" == per-thread ]]; then
        flags+=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1)
    fi
    c++ -std=c++17 -Wall -Wextra -Werror "${flags[@]}" -I"$prefix/include/cuda-emulator/include" \
        "$here/probe.cpp" "$archive" -pthread -o "$work/replay-$mode"
    for sentinel in -99 1234567; do
        expected="$here/gb10-$sentinel.txt"
        observed="$work/observed-$mode-$sentinel.txt"
        "$work/replay-$mode" "$sentinel" < "$here/inputs.txt" > "$observed"
        diff -u "$expected" "$observed"
        cat "$observed"

        # Row two is the sole zero-width configuration. Refuse both former success
        # outputs and check each output independently for a refusal-time clobber.
        awk 'NR == 2 {$7=0; $8=8; $9=0; $10=1152} {print}' "$observed" > "$work/old-success.txt"
        for column in 8 10; do
            awk -v column="$column" 'NR == 2 {$column=0} {print}' "$observed" > "$work/zero-$column.txt"
        done
        for control in old-success zero-8 zero-10; do
            status=0
            diff -q "$expected" "$work/$control.txt" >/dev/null || status=$?
            test "$status" -eq 1
        done
        printf '%s, sentinel %s: gate 1586 and both gate 1195 controls matched; old success and both zero-output faults rejected\n' "$mode" "$sentinel"
    done
done

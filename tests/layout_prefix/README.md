# Layout prefix

Run the standalone CPU check from the repository root with GNU C++17 on Linux.

```sh
out=$(mktemp -d) &&
g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include emu/api.cpp tests/layout_prefix/check.cpp \
    -o "$out/check" && "$out/check"
```

The consumer computes the expected words from its own types. The return must
always be the total word count. Requests for 0, 1, one short, exactly the
total, one extra and `UINT32_MAX` must copy only the requested prefix up to
that total. The maximum request is a limit, never an allocation size.
Each call uses a fresh buffer with a leading guard and two trailing guards.
All words outside the prefix must retain each of two complementary fills.

The same checker must reject a copied count substituted for the total on
all short requests, an altered last word on every nonempty prefix and a
one-word overrun on every request. These are isolated changes to the observed
result or a scratch copy. Even the overrun stays inside the allocated array.
This tests the host layout query only.

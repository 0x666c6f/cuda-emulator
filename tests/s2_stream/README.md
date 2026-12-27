# Synchronous stream and S2 packing

`SPARKPLUG_EMU_SYNC_STREAM` makes the Sparkplug adapter include
[sync_stream.h](../../adapters/sparkplug/sync_stream.h). It is off by default and
outside API 2. Without it, the adapter still drops `SPK_CUDA` calls, and
`emu::runtime` still has no stream and no `probe_out`.

With it, `SPK_CUDA` is Sparkplug's own macro: it makes the call and returns an
error. `emu::sync_runtime` creates a runtime with one stream and 16 guarded bytes
at `probe_out`. Launches, fills and pitched copies must name that stream.

From the emulator root on little-endian Linux, with GNU C++17, Python 3, a
Sparkplug checkout and a new build path:

```sh
nice -n 15 python3 -IB tests/s2_stream/check.py interface "$SPARKPLUG_ROOT" /tmp/new-stream
nice -n 15 python3 -IB tests/s2_stream/check.py s2 "$SPARKPLUG_ROOT" /tmp/new-s2
```

The driver checks the SHA-256 of eight Sparkplug files, as they are at
`daa208b9142bcdd594e85aae89a371ba24d63e94`, and builds from private copies.

- `interface` runs a small synthetic launcher. It checks the values at the probe,
  a pitched copy, and that `SPARKPLUG_EMU_BLOCK_ORDER` reaches the launch. An error
  must come back through `SPK_CUDA`. A build without the opt-in must keep the
  default behavior. Every refusal must stop the process with its own message.
  It also runs the `link` check below with Sparkplug's own launcher.
- `s2` runs `spk_rt_s2_pack` and its two kernels from `k08_s2.cu` unchanged. It
  compares the status, statistics, image and all records with the scalar fixture in
  [tests/atomic_max](../atomic_max/README.md). The cases are 1,674 and 1,675 far rows,
  with and without installation, in three block orders. It also checks two error
  returns, two wrong streams and five faults in a private copy of the launcher.

`python3 -IB tests/s2_stream/check.py link` needs no Sparkplug checkout. A second
object with unchecked launches of the same kernel type must not change the checked
ones, nor they it, in both link orders at `-O0` and `-O2`. A small
[stand-in](stand_in/common.cuh) replaces Sparkplug's header. CTest runs this check
as `launch_link_order` with `-DSPARKPLUG_EMULATOR_FIXTURES=ON`, as CPU CI does.
The other two modes are run by hand.

Refused: the side stream, a null or foreign stream, any launch attribute, a
second runtime on a thread, calls from inside a kernel, other copy kinds,
overlapping copies, access past the probe, and a blocking copy before the
stream was synchronized.

Each call has its effect at once, so the tests do not model asynchronous
execution, overlap between streams or device memory ordering. The S2 decode
kernels are not run. The records are synthetic, and this is not device parity.
